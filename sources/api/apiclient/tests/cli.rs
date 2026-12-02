use std::process::Command;
use test_case::test_case;

#[test]
fn help_lists_available_commands() {
    let output = Command::new(env!("CARGO_BIN_EXE_apiclient"))
        .arg("--help")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let help = String::from_utf8(output.stderr).unwrap();
    assert!(help.contains("get options:"));
    assert!(help.contains("lockdown options:"));
    assert_eq!(help.contains("exec options:"), cfg!(feature = "exec"));
    assert_eq!(
        help.contains("Execute a command in a host container."),
        cfg!(feature = "exec")
    );
}

#[cfg(not(feature = "exec"))]
#[test_case(&["exec"]; "bare exec")]
#[test_case(&["exec", "admin", "true"]; "exec command")]
#[test_case(&["exec", "-T", "admin", "--", "true"]; "exec with separator")]
fn rejects_exec_before_connecting(args: &[&str]) {
    let temp = tempfile::tempdir().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_apiclient"))
        .arg("--socket-path")
        .arg(temp.path().join("missing.sock"))
        .args(args)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(error.contains("Usage: apiclient"), "{error}");
    assert!(!error.contains("exec options:"), "{error}");
}

#[test_case(&["get", "/os"]; "get")]
#[test_case(&["raw", "-u", "/os"]; "explicit raw")]
#[test_case(&["-u", "/os"]; "implicit raw")]
#[cfg_attr(feature = "exec", test_case(&["exec", "-T", "admin", "true"]; "exec"))]
fn accepted_commands_reach_socket(args: &[&str]) {
    let temp = tempfile::tempdir().unwrap();
    let socket = temp.path().join("missing.sock");
    let output = Command::new(env!("CARGO_BIN_EXE_apiclient"))
        .arg("--socket-path")
        .arg(&socket)
        .args(args)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(error.contains("No such file or directory"), "{error}");
    assert!(!error.contains("Usage:"), "{error}");
}
