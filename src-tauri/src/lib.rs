use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;
use tauri::{Manager, RunEvent};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

struct TrainerProcess(Mutex<Option<Child>>);

fn spawn_local_trainer() -> Option<Child> {
    // Skip if trainer is already listening on 127.0.0.1:8765
    if TcpStream::connect_timeout(&"127.0.0.1:8765".parse().unwrap(), Duration::from_millis(150)).is_ok() {
        return None;
    }

    // Locate trainer/server.py relative to dev project or executable directory
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("trainer").join("server.py"));
        if let Some(parent) = cwd.parent() {
            candidates.push(parent.join("trainer").join("server.py"));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("trainer").join("server.py"));
            if let Some(p1) = dir.parent() {
                candidates.push(p1.join("trainer").join("server.py"));
                if let Some(p2) = p1.parent() {
                    candidates.push(p2.join("trainer").join("server.py"));
                    if let Some(p3) = p2.parent() {
                        candidates.push(p3.join("trainer").join("server.py"));
                    }
                }
            }
        }
    }
    candidates.push(PathBuf::from(
        r"J:\WorkSpace\mediapipe\google-ai-edge\mediapipe-desktop\trainer\server.py",
    ));

    let script_path = candidates.into_iter().find(|p| p.exists())?;
    let python_exe = PathBuf::from(r"J:\Cache\venvs\mediapipe_env\Scripts\python.exe");
    let python_bin = if python_exe.exists() {
        python_exe
    } else {
        PathBuf::from("python")
    };

    let mut cmd = Command::new(python_bin);
    cmd.arg(&script_path)
        .env("YOLO_CONFIG_DIR", r"J:\Cache\ultralytics")
        .env("TORCH_HOME", r"J:\Cache\torch")
        .env("HF_HOME", r"J:\Cache\huggingface")
        .env("TEMP", r"J:\Cache\tmp")
        .env("TMP", r"J:\Cache\tmp")
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(target_os = "windows")]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    cmd.spawn().ok()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let child = spawn_local_trainer();

    let app = tauri::Builder::default()
        .manage(TrainerProcess(Mutex::new(child)))
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            if let Some(state) = app_handle.try_state::<TrainerProcess>() {
                if let Ok(mut guard) = state.0.lock() {
                    if let Some(mut proc) = guard.take() {
                        let _ = proc.kill();
                    }
                }
            }
        }
    });
}
