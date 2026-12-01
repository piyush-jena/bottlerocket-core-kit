# Encrypted Storage Implementation

This document describes how Bottlerocket implements encrypted storage for both the data partition (`/local`) and the datastore directory (`/.bottlerocket/datastore`).

## Overview

Bottlerocket's encrypted storage feature provides:

- **Block device encryption** using LUKS2 for the `/local` partition
- **Directory encryption** using fscrypt for `/.bottlerocket/datastore`
- **TPM2-based key management** with automatic unlocking
- **Boot phase measurements** for attestation and policy enforcement
- **Transparent operation** with no user intervention required

All encryption keys are sealed to TPM2 PCRs, ensuring data can only be decrypted when the system boots in a trusted state.

> The LUKS2 flow above applies to `encrypted-storage` variants. Variants that also enable `ephemeral-encryption-keys` use plain-mode dm-crypt with a per-boot key instead;
fscrypt datastore encryption is unchanged. See [Ephemeral Encryption Keys](#ephemeral-encryption-keys).

## Architecture

### Components

1. **rottweiler** - Unified storage encryption helper (Rust binary)
2. **systemd services** - Orchestrate encryption, unlocking, and measurements
3. **TPM2** - Hardware security module for key sealing and measurements
4. **systemd-creds** - Encrypts keys with TPM2 PCR binding
5. **cryptsetup** - LUKS2 block device encryption
6. **fscrypt** - Directory-level encryption

### Key Storage

Encryption keys are stored in `/.bottlerocket/keystore/` as TPM2-sealed credentials:
- `datastore` - Key for `/.bottlerocket/datastore` (fscrypt)
- `bottlerocket-data` - Key for `/dev/disk/by-partlabel/BOTTLEROCKET-DATA` (LUKS2)

Keys are:
- 64 bytes of random data from `/dev/random`
- Encrypted with `systemd-creds` using TPM2 PCR binding
- Automatically decrypted during boot when PCR values match

### TPM2 PCR Binding

Keys are bound to specific TPM2 Platform Configuration Registers (PCRs):

| PCR | Purpose | Why Included |
|-----|---------|--------------|
| 4 | Boot code (UKI, or shim, GRUB and kernel) | Ensures kernel hasn't changed (if updates disabled) |
| 7 | Secure Boot policy | Prevents boot of unsigned code |
| 9 | Kernel command line (includes dm-verity root hash); on UKI images, also the sd-stub generated initrd | Ensures userspace hasn't changed (if updates disabled) |
| 11 | UKI sections (UKI only) and boot phase | Tracks boot progression |
| 14 | Machine-owner keys (MOK) | Validates custom certificates |

Additional PCRs used for measurements (not bound to keys):

| PCR | Purpose | Usage |
|-----|---------|-------|
| 8 | OS settings | Measured after configuration completes |
| 10 | (Reserved) | Reserved for future use |

**PCR selection logic:**
- **With in-place updates enabled**: PCRs 7+11+14 (allows kernel/userspace updates)
- **With in-place updates disabled**: PCRs 4+7+9+11+14 (locks to specific kernel/userspace)

This ensures encrypted data can only be accessed when booting a trusted configuration.

## Boot Flow

### First Boot

```
1. tpm2.target
   ↓
2. encrypt-local-fs.service
   - Checks if /dev/disk/by-partlabel/BOTTLEROCKET-DATA is unencrypted
   - Generates random key → /.bottlerocket/keystore/bottlerocket-data
   - Encrypts key with systemd-creds (TPM2 PCRs 7+11+14 or 4+7+9+11+14)
   - Formats partition with LUKS2 using the key
   ↓
3. unlock-local-fs.service
   - Decrypts key from /.bottlerocket/keystore/bottlerocket-data
   - Attaches LUKS device as /dev/mapper/BOTTLEROCKET-DATA
   ↓
4. prepare-local-fs.service
   - Creates filesystem on /dev/mapper/BOTTLEROCKET-DATA if needed
   ↓
5. local.mount
   - Mounts /dev/mapper/BOTTLEROCKET-DATA to /local
   ↓
6. encrypt-datastore.service
   - Enables encrypt feature on BOTTLEROCKET-PRIVATE filesystem
   - Generates random key → /.bottlerocket/keystore/datastore
   - Encrypts key with systemd-creds (TPM2 PCRs)
   - Sets fscrypt policy on /.bottlerocket/datastore
   ↓
7. unlock-datastore.service
   - Decrypts key from /.bottlerocket/keystore/datastore
   - Adds key to kernel keyring, unlocking directory
```

### Subsequent Boots

```
1. tpm2.target
   ↓
2. encrypt-local-fs.service
   - Checks if already encrypted → skips (ExecCondition fails)
   ↓
3. unlock-local-fs.service
   - Decrypts key and attaches LUKS device
   ↓
4. prepare-local-fs.service
   - Filesystem already exists → skips
   ↓
5. local.mount
   - Mounts encrypted partition
   ↓
6. encrypt-datastore.service
   - Directory already encrypted → skips (ExecCondition fails)
   ↓
7. unlock-datastore.service
   - Decrypts key and unlocks directory
```

## Service Details

### Block Device Encryption (/local)

#### encrypt-local-fs.service

**Purpose:** One-time setup to encrypt the BOTTLEROCKET-DATA partition.

**Key behaviors:**
- Only runs if TPM2 is available (`ConditionSecurity=tpm2`)
- Only runs if partition is unencrypted (`ExecCondition`)
- Generates 64-byte random key
- Encrypts key with TPM2 PCR binding
- Formats partition with LUKS2 (PBKDF2, 1000 iterations)

**Dependencies:**
- After: `tpm2.target`, `dev-disk-by-partlabel-BOTTLEROCKET-DATA.device`
- Before: `unlock-local-fs.service`
- Required by: `unlock-local-fs.service`

#### unlock-local-fs.service

**Purpose:** Decrypt and attach the LUKS device on every boot.

**Key behaviors:**
- Decrypts key from keystore using TPM2
- Attaches LUKS device as `/dev/mapper/BOTTLEROCKET-DATA`
- Detaches on shutdown (`ExecStop`)

**Dependencies:**
- After: `cryptsetup-pre.target`, `systemd-udevd-kernel.socket`
- Before: `cryptsetup.target`, `local-fs.target`
- Required by: `local-fs.target`

#### prepare-local-fs.service (modified)

**Drop-in:** `prepare-local-fs-encrypted.conf`

**Changes:**
- Operates on `/dev/mapper/BOTTLEROCKET-DATA` instead of raw partition
- Depends on `unlock-local-fs.service`

#### local.mount (modified)

**Drop-in:** `local-mount-encrypted.conf`

**Changes:**
- Mounts `/dev/mapper/BOTTLEROCKET-DATA` instead of raw partition

#### repart-local.service (modified)

**Drop-in:** `repart-local-encrypted.conf`

**Changes:**
- Resizes LUKS container after partition resize
- Uses `rottweiler resize block-device` command

### Directory Encryption (/.bottlerocket/datastore)

#### encrypt-datastore.service

**Purpose:** One-time setup to encrypt the datastore directory.

**Key behaviors:**
- Only runs if TPM2 is available
- Only runs if directory is unencrypted (`ExecCondition`)
- Enables encrypt feature on ext4 filesystem (`tune2fs -O encrypt`)
- Generates 64-byte random key
- Encrypts key with TPM2 PCR binding
- Sets fscrypt policy on directory

**Dependencies:**
- After: `tpm2.target`
- Before: `unlock-datastore.service`
- Required by: `unlock-datastore.service`

#### unlock-datastore.service

**Purpose:** Unlock the encrypted directory on every boot.

**Key behaviors:**
- Decrypts key from keystore using TPM2
- Adds key to kernel keyring
- Directory becomes accessible

**Dependencies:**
- Before: `migrator.service`, `storewolf.service`
- Required by: `migrator.service`, `storewolf.service`

## Ephemeral Encryption Keys

Variants with the `ephemeral-encryption-keys` image feature (in addition to `encrypted-storage`) replace the LUKS2 flow
with plain-mode dm-crypt for `BOTTLEROCKET-DATA`, `BOTTLEROCKET-PRIVATE`, and the `EPHEMERAL-DATA` device:

- Each key is 64 bytes from `/dev/random`, TPM2-sealed into the `/run/rottweiler` tmpfs keystore to ensure it can be
decrypted only if the system is in a trusted state, and deleted (`ExecStartPost=rottweiler delete-key`) within the
service that opened the device
- No key or data persists: every boot generates a new key, making prior contents unreadable, and recreates the filesystem
- The datastore still uses `fscrypt`, via a combined `encrypt-unlock-datastore.service`

### Boot Flow (Every Boot)

```
1. encrypt-unlock-local-fs.service
   - Generates a per-boot key, opens BOTTLEROCKET-DATA as /dev/mapper/BOTTLEROCKET-DATA (plain mode)
   - Creates the filesystem, grows the partition, resizes the mapper
   - Deletes the key
   ↓
2. prepare-local-fs.service
   - No-op: filesystem already created in step 1
   ↓
3. local.mount
   - Mounts /dev/mapper/BOTTLEROCKET-DATA to /local
   ↓
4. repart-local.service
   - systemd-repart grow is masked (done in step 1)
   - systemd-growfs /local grows the filesystem to fill the resized mapper
```

```
1. encrypt-unlock-private-fs.service
   - Generates a per-boot key, opens BOTTLEROCKET-PRIVATE as /dev/mapper/BOTTLEROCKET-PRIVATE (plain mode)
   - Deletes the key
   ↓
2. prepare-private-fs.service
   - Creates filesystem on /dev/mapper/BOTTLEROCKET-PRIVATE (mkfs.ext4 -O encrypt)
   ↓
3. .bottlerocket.mount
   - Mounts /dev/mapper/BOTTLEROCKET-PRIVATE to /.bottlerocket
   ↓
4. encrypt-unlock-datastore.service
   - Seals a key into /run/rottweiler, sets fscrypt policy, unlocks /.bottlerocket/datastore
   - Deletes the key
```

### Services

#### encrypt-unlock-local-fs.service

**Purpose:** Encrypt and open the BOTTLEROCKET-DATA partition on every boot.

**Key behaviors:**
- Generates a per-boot key, opens the plain-mode mapper, and creates the filesystem before the partition grow, so the
unit waits only on the raw device node, not the by-partlabel symlink recreated by resize
- Grows the partition (`systemd-repart`) and resizes the mapper (`rottweiler resize block-device`)
- Deletes the key (`ExecStartPost=rottweiler delete-key`)
- Detaches on shutdown (`ExecStop`)

**Dependencies:**
- After: `dev-disk-by-partlabel-BOTTLEROCKET-DATA.device`, `cryptsetup-pre.target`, `systemd-udevd-kernel.socket`, `tpm2.target`
- Before: `cryptsetup.target`, `blockdev@dev-mapper-BOTTLEROCKET-DATA.target`
- Required by: `local-fs.target`

#### encrypt-unlock-private-fs.service

**Purpose:** Encrypt and open the BOTTLEROCKET-PRIVATE partition on every boot.

**Key behaviors:**
- Generates a per-boot key and opens the plain-mode mapper
- Deletes the key (`ExecStartPost=rottweiler delete-key`)
- `RequiresMountsFor=/run/rottweiler` so the key lands on the tmpfs keystore, not a plain `/run`
- Detaches on shutdown (`ExecStop`)

**Dependencies:**
- After: `dev-disk-by-partlabel-BOTTLEROCKET-PRIVATE.device`, `cryptsetup-pre.target`, `systemd-udevd-kernel.socket`, `tpm2.target`
- Before: `cryptsetup.target`, `blockdev@dev-mapper-BOTTLEROCKET-PRIVATE.target`
- Required by: `prepare-private-fs.service`

#### encrypt-unlock-datastore.service

**Purpose:** Encrypt and unlock `/.bottlerocket/datastore` on every boot, replacing the `encrypt-datastore.service` / `unlock-datastore.service` pair.

**Key behaviors:**
- Seals a per-boot key into the tmpfs keystore, sets the fscrypt policy, and unlocks the directory
- Deletes the key (`ExecStartPost=rottweiler delete-key`)
- `RequiresMountsFor=/.bottlerocket /run/rottweiler`

**Dependencies:**
- Before: `migrator.service`, `storewolf.service`
- Required by: `migrator.service`, `storewolf.service`

#### prepare-local-fs.service (modified)

**Drop-in:** `prepare-local-fs-ephemeral.conf`

**Changes:**
- No-op: filesystem is created by `encrypt-unlock-local-fs.service`
- `BindsTo` `encrypt-unlock-local-fs.service`

#### local.mount (modified)

**Drop-in:** `local.mount.d/10-ephemeral.conf` (reuses the `local-mount-encrypted.conf` source; the mapper name is identical in both modes)

**Changes:**
- Mounts `/dev/mapper/BOTTLEROCKET-DATA` instead of raw partition

#### .bottlerocket.mount (modified)

**Drop-in:** `bottlerocket-mount-ephemeral.conf`

**Changes:**
- Mounts `/dev/mapper/BOTTLEROCKET-PRIVATE` instead of raw partition
- Requires `prepare-private-fs.service`

#### repart-local.service (modified)

**Drop-in:** `repart-local-ephemeral.conf`

**Changes:**
- Masks the base `systemd-repart` grow (done in `encrypt-unlock-local-fs.service`)
- Keeps `systemd-growfs /local` to grow the filesystem to the resized mapper

## TPM2 Measurements

Bottlerocket measures boot into the TPM2 PCRs. There are two boot paths:

- **Direct UKI** (`image-format = "uki"`, the `aws-mantle-1` variants): UEFI runs the signed Unified Kernel Image from the UEFI fallback boot path. The UKI is systemd-stub with the kernel, command line, `uname` and os-release embedded.
- **GRUB** (all other `encrypted-storage` variants, such as `aws-ecs-3` and `aws-ecs-4`): UEFI runs shim, shim runs GRUB, and GRUB loads the kernel.

Firmware, shim, systemd-stub and the kernel's EFI stub record their measurements in the firmware event log.
`rottweiler` extends PCR 8, the PCR 11 boot phases, and PCR 9 (GRUB only) from userspace with `tpm2_pcrextend`. These extends are not in the event log.

The Predicted column says whether pcrsys, the crate in [bottlerocket-os/twoliter](https://github.com/bottlerocket-os/twoliter) behind `twoliter predict-pcrs`, predicts the PCR from the AMI, in SHA-256 and SHA-384.

| PCR | Direct UKI | GRUB | Predicted |
|-----|------------|------|-----------|
| 0 | Platform firmware | Same | Yes (fixed on Nitro) |
| 1 | Boot variables | Same | No (differs per instance) |
| 2 | Separator only | Same | Yes |
| 3 | Separator only | Same | Yes |
| 4 | UKI (firmware) | shim (firmware), GRUB and kernel (shim) | UKI: yes. GRUB: only without in-place updates |
| 5 | GPT, Exit Boot Services (firmware) | Same events; the GPT changes between boots | Yes (GRUB: one value per GPT state) |
| 6 | Separator only | Same | Yes |
| 7 | Secure Boot policy and authority (firmware) | Adds `SbatLevel` and `MokListRT` (shim) | Yes |
| 8 | EC2 user data, then settings (rottweiler) | Same | No (launch inputs) |
| 9 | Command line, os-release initrd (kernel EFI stub) | `/proc/cmdline` (rottweiler); on aarch64, GRUB's command line first (kernel EFI stub) | UKI: yes. GRUB: only without in-place updates |
| 10 | Unused (IMA is disabled) | Same | Yes (zero) |
| 11 | UKI sections (systemd-stub), then boot phases (rottweiler) | Boot phases only | Yes (one value per phase) |
| 12, 13, 15 | Unused | Same | Yes (zero) |
| 14 | Unused | MOK lists (shim) | Yes (UKI: zero) |
| 16-23 | Unused | Same | No (`predict-pcrs` covers PCRs 0-15 only) |

PCR 12 and 13 stay unused because the ESP has no systemd-stub add-ons, credentials or system extensions. Secure Boot also makes systemd-stub ignore a command line passed from the boot option.
PCR 15 stays unused because Bottlerocket ships none of systemd's `systemd-pcr*` units.

Each PCR section below describes the Direct UKI path first, then what differs on GRUB-based variants.

### PCR 0: Platform firmware

Three events extend PCR 0, and all of them depend on the platform firmware. On AWS, the Nitro firmware logs the same events on every instance, which fixes PCR 0 at a constant, as the [AWS NitroTPM attestation document page](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/nitrotpm-attestation-document-content.html) states. pcrsys predicts that constant.

### PCR 1: Platform configuration

The firmware measures the UEFI boot option variables into PCR 1: `BootOrder`, then one `Boot####` variable for each boot option, such as the entries for the root and data EBS volumes. A separator follows them.

pcrsys skips PCR 1 for AWS variants. A prediction would need the EBS volume IDs, which differ for every launched instance and are unknown at build time. PCR 1 differs between two instances launched from the same AMI.

### PCR 2: Option ROM code

PCR 2 holds the firmware's measurements of non-OS executables, such as UEFI drivers and Option ROM code (extra firmware on hardware that can run before the OS starts). On AWS there is no such code, so the firmware measures only a separator into PCR 2. A separator is the event that the firmware logs to end its own measurements and hand control to the boot loader.

### PCR 3: Option ROM configuration and data

PCR 3 holds the firmware's measurements of configuration data for non-OS executables, such as Option ROM configuration and data passed to UEFI drivers. As with PCR 2, the firmware measures only a separator into PCR 3 on AWS.

### PCR 4: EFI boot executable code

PCR 4 holds the firmware's measurements of boot loaders and EFI applications. The firmware measures each one as its PE/COFF Authenticode hash.

On UKI images, PCR 4 holds three events: the action string "Calling EFI Application from Boot Option", a separator, and then the Authenticode hash of the UKI.

On GRUB-based variants, PCR 4 holds three boot executables after the same action string and separator. The firmware measures shim, then shim measures GRUB and the kernel, each as its Authenticode hash. pcrsys predicts PCR 4 only for images without `in-place-updates`, because an update replaces the kernel. The `aws-ecs-*` variants have in-place updates.

### PCR 5: GPT and boot configuration

The firmware starts PCR 5 with a separator. It then measures the disk's GPT header and partition entries, and finally the two action strings "Exit Boot Services Invocation" and "Exit Boot Services Returned with Success".

UKI images have no BOOT-A or BOOT-B partitions (the ESP holds the UKI), no B bank and no `signpost`, so nothing changes the GPT attribute bits at runtime. Only one GPT state is reachable, so pcrsys hashes the GPT as built and predicts a single value.

On GRUB-based variants, the firmware measures the same events, but the GPT changes between boots. GRUB and `signpost` change the priority, tries-left and successful bits of BOOT-A and BOOT-B, and the boot-succeeded bit of PRIVATE. pcrsys predicts one value for each reachable attribute state: 12 for a single bank, and 72 with in-place updates.

### PCR 6: Manufacturer-specific platform events

PCR 6 holds the firmware's measurements of OEM-specific attributes and events. On AWS there are none, so the firmware measures only a separator into PCR 6.

### PCR 7: Secure Boot policy and authority

PCR 7 holds the firmware's measurements of the state that governed Secure Boot: the policy variables, the trusted key databases, and the certificate that verified the first boot component.

The firmware measures, in this order:

1. `SecureBoot`, which says that Secure Boot is enabled
2. `PK`, the platform key
3. `KEK`, the key exchange keys
4. `db`, the allowed signature database
5. `dbx`, the revoked signature database
6. a separator
7. the `db` certificate that verified the UKI

Each variable measurement covers the variable's GUID, name and data. pcrsys predicts PCR 7 on the assumption that Secure Boot is enabled.

On GRUB-based variants, shim adds two measurements after the `db` certificate that verified shim: its SBAT policy (`SbatLevel`), then `MokListRT`, shim's vendor certificate, which verified GRUB and the kernel.

### PCR 8: Runtime configuration

PCR 8 holds Bottlerocket's own measurements of the launch and runtime configuration. rottweiler extends it twice from userspace:

| Order | Unit | Input |
|-------|------|-------|
| 1 | `measure-user-data.service`, before `settings-applier.service` and `early-boot-config.service` | EC2 IMDS user data |
| 2 | `measure-settings.service`, after `settings-applier.service` and `apiserver.service`, before `bootstrap-commands.service` | Canonicalized API settings |

The user data measurement runs exactly once per boot, whether or not user data exists. It separates three cases, so a verifier can tell them apart:

- Present user data is measured as the prefix `ec2-imds-user-data:v1:` followed by the raw IMDS bytes.
- Present but empty user data gives the prefix alone.
- Absent user data is measured as the marker `ec2-imds-user-data:v1:absent`.

The settings measurement hashes the output of `apiclient get settings --exclude settings.updates.seed --exclude settings.network.hostname --canonicalize`. The two excluded settings keep a new update seed or a DHCP-assigned hostname from changing the register. The measured bytes include the trailing newline that `apiclient` prints.

The first input is a property of the launch. The second depends on the launch and the image: it combines the image's setting defaults, values from its setting generators (such as the region), and the user data. pcrsys does not predict PCR 8. A verifier that knows these inputs can compute it.

### PCR 9: Kernel command line and inserted initrd

PCR 9 holds the kernel command line and the initrd that systemd-stub hands to the kernel.

The kernel's EFI stub measures two tagged events, in this order: its load options (the command line), then the initrd. systemd-stub passes the UKI's `.cmdline` to the kernel as its load options.

To predict the first event, pcrsys reads the UKI's `.cmdline` up to its terminating NUL and encodes it in UTF-16 little-endian, with a terminating NUL (two zero bytes).

systemd-stub builds the initrd from the UKI's `.initrd`, `.ucode`, `.pcrsig`, `.pcrpkey`, `.profile` and `.osrel` sections. A Bottlerocket UKI carries only `.osrel`, so the measured initrd is the cpio (newc) archive that systemd-stub builds, which holds a copy of os-release.

`measure-cmdline.service` skips UKI images.

On GRUB-based variants, `measure-cmdline.service` runs `rottweiler measure kernel-command-line` before `sysinit.target`. It measures `/proc/cmdline` as read, including its trailing newline. `/proc/cmdline` includes the bootconfig parameters. On aarch64, the kernel's EFI stub first measures the command line that GRUB passes to the kernel, in UTF-16 little-endian. On x86_64, there is no such measurement. pcrsys predicts PCR 9 only for images without `in-place-updates`, because an update changes the dm-verity root hash.

### PCR 11: UKI sections and cumulative boot phases

PCR 11 holds two kinds of measurement that add up in one register: the UKI's own sections, which systemd-stub measures before the kernel starts, and the boot phase milestones, which rottweiler measures as the system comes up.

On UKI images, PCR 11 starts at zero. systemd-stub measures each section that is present, with two extends per section: first the hash of the section name including its NUL terminator, then the hash of the section contents. Bottlerocket UKIs carry five sections, which systemd-stub measures in this order: `.linux`, `.osrel`, `.cmdline`, `.uname` and `.sbat`.

For the boot phases, `rottweiler measure pcrphase <phase>` extends PCR 11 with the phase name as raw bytes, with no newline and no NUL terminator. Bottlerocket's own `systemd-pcrphase-sysinit.service`, `systemd-pcrphase-preconfigured.service`, `systemd-pcrphase-configured.service` and `systemd-pcrphase-multi-user.service` run it when their target is reached. When they stop at shutdown, `systemd-pcrphase-multi-user.service` extends `shutdown` and `systemd-pcrphase-sysinit.service` extends `final`. systemd's own `systemd-pcrphase` units are not shipped.

pcrsys predicts seven candidates. S is the value after the section measurements, and H(x, y) extends x with y:

| Candidate | Value | Meaning |
|-----------|-------|---------|
| 0 | S | systemd-stub finished |
| 1 | H(S, `sysinit`) | `sysinit.target` reached |
| 2 | H(1, `preconfigured`) | `preconfigured.target` reached |
| 3 | H(2, `configured`) | `configured.target` reached |
| 4 | H(3, `ready`) | `multi-user.target` reached |
| 5 | H(4, `shutdown`) | Shutdown begun |
| 6 | H(5, `final`) | Final shutdown phase |

We provide a value for each milestone, because any of them can be valid, depending on when the running system performs remote attestation. A running host reads candidate 4.

On GRUB-based variants, there are no UKI sections. PCR 11 starts at zero and holds only the boot phases, so the first of the seven candidates is zero.

**Security model:** Keys sealed to PCR 11 can only be unsealed if the system has not advanced beyond the boot phase during which they were generated. For example:

- **Local storage and datastore keys** are generated before `sysinit` completes, so they can never be unsealed after the `sysinit` phase on any boot
- This provides time-limited access: keys are only accessible during early boot when needed
- After initial setup, keys become permanently inaccessible, reducing attack surface
- Ephemeral storage keys are sealed to the phase when first initialized (preconfigured, configured, or multi-user), preventing initialization from being moved to an earlier phase

### PCR 14: Machine-owner keys

On UKI images, PCR 14 is unused, because there is no shim. pcrsys predicts it as zero.

On GRUB-based variants, shim measures three of its machine-owner key (MOK) variables into PCR 14. It measures `MokList` first, a certificate list that holds shim's vendor certificate. `MokListX`, an empty SHA-256 revocation list, comes next, and `MokListTrusted`, a flag that is set, comes last. pcrsys predicts PCR 14.

### PCR 10, 12, 13, 15-23: Unused

Nothing in Bottlerocket extends PCR 10 (IMA is disabled), PCR 12, PCR 13, or PCRs 15-23. pcrsys predicts PCRs 10, 12, 13 and 15 as zero. `predict-pcrs` covers PCRs 0-15 only, so it does not predict PCRs 16-23.

## Implementation Details

### Key Generation

Keys are generated using `/dev/random` (blocking, cryptographically secure):

```rust
let mut random_bytes = vec![0u8; 64];
fs::File::open("/dev/random")?.read_exact(&mut random_bytes)?;
```

### Key Encryption

Keys are encrypted using `systemd-creds` with TPM2 PCR binding:

```bash
systemd-creds encrypt - - \
  --name <key-id> \
  --with-key=tpm2 \
  --tpm2-pcrs=7+11+14  # or 4+7+9+11+14 if updates disabled
```

### LUKS2 Formatting

Block devices are formatted with minimal PBKDF2 iterations (1000) since keys are already high-entropy:

```bash
cryptsetup luksFormat \
  --type luks2 \
  --pbkdf pbkdf2 \
  --pbkdf-force-iterations 1000 \
  --batch-mode \
  <device> -
```

This matches systemd's behavior and avoids unnecessary key stretching.

### Plain Mode Formatting

With `ephemeral-encryption-keys`, block devices are opened in plain mode. No header is written,
so encryption and attach are a single operation, and `--hash plain` uses the key bytes verbatim:

```bash
cryptsetup open \
  --type plain \
  --cipher aes-xts-plain64 \
  --key-size 512 \
  --hash plain \
  --key-file=- \
  --keyfile-size=64 \
  <device> <name>
```

### fscrypt Configuration

Directories are encrypted with:
- **Contents encryption:** AES-256-XTS
- **Filenames encryption:** AES-256-CTS
- **Padding:** 32 bytes
- **Policy version:** v2

Key identifiers are derived using HKDF-SHA512:

```rust
let hkdf = Hkdf::<Sha512>::new(None, key);
hkdf.expand(b"fscrypt\x00\x01", &mut identifier)?;
```

### PCR Extension

PCRs are extended with SHA256, SHA384, and SHA512 hashes:

```bash
tpm2_pcrextend <pcr>:sha256=<hash>,sha384=<hash>,sha512=<hash>
```

## Security Considerations

### Threat Model

**Protects against:**
- Data theft from powered-off systems (disk removal)
- Unauthorized boot configurations (via PCR binding)
- Tampering with kernel, userspace, or boot parameters
- Unauthorized configuration changes (via PCR 8)

**Does not protect against:**
- Physical attacks on running systems (keys in memory)
- Firmware-level compromises before measurements
- Physical TPM attacks (requires specialized equipment)
- Cold boot attacks (DRAM remanence)

### Key Security

- Keys never touch disk in plaintext
- Keys are zeroized after use (Rust `ZeroizeOnDrop`)
- Keys are only accessible when TPM PCRs match expected values
- Keystore directory has restrictive permissions (UMask=0077)

### Update Handling

**With in-place updates enabled:**
- Keys bound to PCRs 7+11+14 (excludes kernel/userspace measurements)
- Kernel and userspace updates work without re-encryption
- Still protected by Secure Boot (PCR 7) and boot phases (PCR 11)

**With in-place updates disabled:**
- Keys bound to PCRs 4+7+9+11+14 (includes kernel/userspace measurements)
- Any kernel or userspace change breaks decryption
- Provides strongest security but requires re-encryption for updates

### Recovery

If TPM PCR values change unexpectedly (e.g., firmware update, hardware change):
- Encrypted data becomes inaccessible
- No built-in recovery mechanism
- Requires backup/restore or data loss

**Mitigation strategies:**
- Test updates in non-production environments
- Maintain backups of critical data
- Consider using PCR policies that allow updates (7+11+14)

## Verification

### Check Encryption Status

```bash
# Check if block device is encrypted
rottweiler check block-device /dev/disk/by-partlabel/BOTTLEROCKET-DATA encrypted

# Check if directory is encrypted
rottweiler check directory /.bottlerocket/datastore encrypted
```

### Verify TPM PCR Values

```bash
# Read current PCR values
tpm2_pcrread sha256:4,7,9,11,14

# View PCR event log
tpm2_eventlog /sys/kernel/security/tpm0/binary_bios_measurements
```

### Check Key Binding

```bash
# List keys in keystore
ls -la /.bottlerocket/keystore/

# Attempt to decrypt a key (requires matching PCR values)
systemd-creds decrypt /.bottlerocket/keystore/bottlerocket-data - --name bottlerocket-data
```

### Verify LUKS Configuration

```bash
# Show LUKS header information
cryptsetup luksDump /dev/disk/by-partlabel/BOTTLEROCKET-DATA

# Check LUKS status
cryptsetup status BOTTLEROCKET-DATA
```

### Verify fscrypt Configuration

```bash
# Check filesystem encryption support
tune2fs -l /dev/disk/by-partlabel/BOTTLEROCKET-PRIVATE | grep encrypt

# Show directory encryption policy
rottweiler check directory /.bottlerocket/datastore encrypted
```

## References

### External Documentation

- [systemd-creds(1)](https://www.freedesktop.org/software/systemd/man/systemd-creds.html) - Credential encryption
- [cryptsetup(8)](https://man7.org/linux/man-pages/man8/cryptsetup.8.html) - LUKS management
- [TPM2 Tools](https://github.com/tpm2-software/tpm2-tools) - TPM2 utilities
- [Linux TPM PCR Registry](https://uapi-group.org/specifications/specs/linux_tpm_pcr_registry/) - PCR definitions

### Source Code

- `sources/rottweiler/` - Storage encryption helper implementation
- `sources/bottlerocket-image-features/` - Parses `encrypted-storage` and `ephemeral-encryption-keys` image features
- `sources/api/apiserver/src/server/ephemeral_storage.rs` - Encrypts `EPHEMERAL-DATA` for `apiclient ephemeral-storage init`
- `packages/release/release.spec` - Service packaging; units split into `release-crypt` (mode-independent), `release-crypt-luks` (LUKS mode), and `release-ephemeral-crypt` (plain mode)
- `packages/release/encrypt-*.service` - Encryption services
- `packages/release/unlock-*.service` - Unlocking services
- `packages/release/encrypt-unlock-*.service` - Combined plain-mode encryption and unlock services
- `packages/release/run-rottweiler.mount` - temporary tmpfs keystore at `/run/rottweiler`
- `packages/release/measure-*.service` - Measurement services
- `packages/release/systemd-pcrphase-*.service` - Boot phase measurements
