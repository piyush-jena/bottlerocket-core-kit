use std::process::Command;

#[test]
fn help_lists_available_options() {
    let output = Command::new(env!("CARGO_BIN_EXE_apiserver"))
        .arg("--help")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let help = String::from_utf8(output.stderr).unwrap();
    assert!(help.contains("--datastore-path PATH"));
    assert!(help.contains("--socket-path PATH"));
    assert_eq!(help.contains("--exec-socket-path"), cfg!(feature = "exec"));
}

#[test]
fn exec_socket_option_matches_compiled_capability() {
    let temp = tempfile::tempdir().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_apiserver"))
        .arg("--datastore-path")
        .arg(temp.path().join("datastore"))
        .arg("--socket-path")
        .arg(temp.path().join("missing/api.sock"))
        .arg("--exec-socket-path")
        .arg(temp.path().join("containerd.sock"))
        .output()
        .unwrap();
    let error = String::from_utf8(output.stderr).unwrap();
    if cfg!(feature = "exec") {
        assert_eq!(output.status.code(), Some(1));
        assert!(error.contains("Unable to bind to"), "{error}");
    } else {
        assert_eq!(output.status.code(), Some(2));
        assert!(output.stdout.is_empty());
        assert!(error.starts_with("Usage:"), "{error}");
    }
}
