use infergrade_runner_engine::{
    run_native_first_run, LlamaCppRuntime, NativeCommandRuntime, NativeFirstRunInput,
};
use std::path::{Path, PathBuf};
use std::time::Duration;

fn temp_path(name: &str, extension: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "infergrade-native-command-runtime-{name}-{}.{extension}",
        std::process::id()
    ))
}

#[cfg(unix)]
fn write_executable(path: &Path, body: &str) {
    use std::os::unix::fs::PermissionsExt;

    std::fs::write(path, body).expect("fake runtime script");
    let mut permissions = std::fs::metadata(path)
        .expect("script metadata")
        .permissions();
    permissions.set_mode(0o755);
    std::fs::set_permissions(path, permissions).expect("script executable");
}

#[cfg(windows)]
fn write_executable(path: &Path, body: &str) {
    std::fs::write(path, body).expect("fake runtime script");
}

#[test]
fn native_command_runtime_executes_process_and_reads_metric_envelope() {
    let extension = if cfg!(windows) { "cmd" } else { "sh" };
    let runtime_path = temp_path("runtime-ok", extension);
    let model_path = temp_path("model", "gguf");
    std::fs::write(&model_path, b"fake model").expect("model file");

    if cfg!(windows) {
        write_executable(
            &runtime_path,
            "@echo off\r\necho generated hello\r\necho INFERGRADE_NATIVE_FIRST_RUN_METRICS {\"load_time_ms\":321,\"time_to_first_token_ms\":45,\"decode_tokens_per_second\":67.5,\"generated_tokens\":9,\"peak_memory_bytes\":123456}\r\n",
        );
    } else {
        write_executable(
            &runtime_path,
            "#!/bin/sh\necho generated hello\necho 'INFERGRADE_NATIVE_FIRST_RUN_METRICS {\"load_time_ms\":321,\"time_to_first_token_ms\":45,\"decode_tokens_per_second\":67.5,\"generated_tokens\":9,\"peak_memory_bytes\":123456}'\n",
        );
    }

    let result = run_native_first_run(
        NativeFirstRunInput {
            model_path: model_path.clone(),
            runtime_hint: Some("fake-native-runtime".to_string()),
            prompt: "hello".to_string(),
            max_tokens: 9,
            upload: false,
        },
        &NativeCommandRuntime::new(runtime_path.clone(), "fake-native-runtime"),
    )
    .expect("command runtime result");

    assert_eq!(result.runtime_id, "fake-native-runtime");
    assert_eq!(result.metrics.load_time_ms, 321);
    assert_eq!(result.metrics.time_to_first_token_ms, 45);
    assert_eq!(result.metrics.decode_tokens_per_second, 67.5);
    assert_eq!(result.metrics.generated_tokens, 9);
    assert_eq!(result.metrics.peak_memory_bytes, Some(123456));
    assert!(result.stdout_preview.contains("generated hello"));
    assert!(result
        .stdout_preview
        .contains("INFERGRADE_NATIVE_FIRST_RUN_METRICS"));

    let _ = std::fs::remove_file(runtime_path);
    let _ = std::fs::remove_file(model_path);
}

#[test]
fn native_command_runtime_drains_chatty_success_before_metric_envelope() {
    let extension = if cfg!(windows) { "cmd" } else { "sh" };
    let runtime_path = temp_path("runtime-chatty", extension);
    let model_path = temp_path("model-chatty", "gguf");
    std::fs::write(&model_path, b"fake model").expect("model file");

    if cfg!(windows) {
        write_executable(
            &runtime_path,
            "@echo off\r\nfor /L %%i in (1,1,6000) do echo chatty-line-%%i-abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz\r\necho INFERGRADE_NATIVE_FIRST_RUN_METRICS {\"load_time_ms\":321,\"time_to_first_token_ms\":45,\"decode_tokens_per_second\":67.5,\"generated_tokens\":9,\"peak_memory_bytes\":123456}\r\n",
        );
    } else {
        write_executable(
            &runtime_path,
            "#!/bin/sh\ni=0\nwhile [ \"$i\" -lt 6000 ]; do echo \"chatty-line-$i-abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz\"; i=$((i + 1)); done\necho 'INFERGRADE_NATIVE_FIRST_RUN_METRICS {\"load_time_ms\":321,\"time_to_first_token_ms\":45,\"decode_tokens_per_second\":67.5,\"generated_tokens\":9,\"peak_memory_bytes\":123456}'\n",
        );
    }

    let result = run_native_first_run(
        NativeFirstRunInput {
            model_path: model_path.clone(),
            runtime_hint: Some("fake-native-runtime".to_string()),
            prompt: "hello".to_string(),
            max_tokens: 9,
            upload: false,
        },
        &NativeCommandRuntime::new(runtime_path.clone(), "fake-native-runtime")
            .with_timeout(Duration::from_secs(5)),
    )
    .expect("chatty runtime should not block on a full pipe");

    assert_eq!(result.metrics.generated_tokens, 9);
    assert!(result.stdout_preview.len() <= 2_000);
    assert!(result.stdout_preview.contains("chatty-line"));

    let _ = std::fs::remove_file(runtime_path);
    let _ = std::fs::remove_file(model_path);
}

#[test]
fn llama_cpp_runtime_executes_cli_and_parses_timings() {
    let extension = if cfg!(windows) { "cmd" } else { "sh" };
    let runtime_path = temp_path("llama-cli-ok", extension);
    let model_path = temp_path("llama-model", "gguf");
    std::fs::write(&model_path, b"fake model").expect("model file");

    if cfg!(windows) {
        write_executable(
            &runtime_path,
            "@echo off\r\necho hello from llama\r\necho llama_print_timings:        load time =     617.57 ms 1>&2\r\necho llama_print_timings:        eval time =    1285.25 ms /    9 runs   (40.16 ms per token, 24.90 tokens per second) 1>&2\r\necho llama_print_timings:       total time =    1901.48 ms /    12 tokens 1>&2\r\n",
        );
    } else {
        write_executable(
            &runtime_path,
            "#!/bin/sh\nsleep 1\necho 'hello from llama'\necho 'llama_print_timings:        load time =     617.57 ms' >&2\necho 'llama_print_timings:        eval time =    1285.25 ms /    9 runs   (40.16 ms per token, 24.90 tokens per second)' >&2\necho 'llama_print_timings:       total time =    1901.48 ms /    12 tokens' >&2\n",
        );
    }

    let result = run_native_first_run(
        NativeFirstRunInput {
            model_path: model_path.clone(),
            runtime_hint: Some("auto".to_string()),
            prompt: "hello".to_string(),
            max_tokens: 9,
            upload: false,
        },
        &LlamaCppRuntime::new(runtime_path.clone(), "llama.cpp-test")
            .with_timeout(Duration::from_secs(5)),
    )
    .expect("llama.cpp runtime result");

    assert_eq!(result.runtime_id, "llama.cpp-test");
    assert_eq!(result.metrics.load_time_ms, 618);
    assert_eq!(result.metrics.generated_tokens, 9);
    assert_eq!(result.metrics.decode_tokens_per_second, 24.9);
    if cfg!(windows) {
        assert!(result.metrics.time_to_first_token_ms <= 5_000);
    } else {
        assert!(result.metrics.time_to_first_token_ms >= 900);
    }
    assert!(result.stdout_preview.contains("hello from llama"));

    let _ = std::fs::remove_file(runtime_path);
    let _ = std::fs::remove_file(model_path);
}

#[test]
fn llama_cpp_runtime_disables_prompt_echo_before_measuring_ttft() {
    let extension = if cfg!(windows) { "cmd" } else { "sh" };
    let runtime_path = temp_path("llama-cli-no-prompt", extension);
    let model_path = temp_path("llama-model-no-prompt", "gguf");
    let args_path = temp_path("llama-args-no-prompt", "txt");
    std::fs::write(&model_path, b"fake model").expect("model file");

    if cfg!(windows) {
        write_executable(
            &runtime_path,
            &format!(
                "@echo off\r\necho %* > \"{}\"\r\nping -n 2 127.0.0.1 > nul\r\necho generated token\r\necho llama_print_timings:        load time =     1500.00 ms 1>&2\r\necho llama_print_timings:        eval time =    1000.00 ms /    4 runs   (250.00 ms per token, 4.00 tokens per second) 1>&2\r\n",
                args_path.display()
            ),
        );
    } else {
        write_executable(
            &runtime_path,
            &format!(
                "#!/bin/sh\nprintf '%s\\n' \"$*\" > '{}'\nsleep 1\necho 'generated token'\necho 'llama_print_timings:        load time =     1500.00 ms' >&2\necho 'llama_print_timings:        eval time =    1000.00 ms /    4 runs   (250.00 ms per token, 4.00 tokens per second)' >&2\n",
                args_path.display()
            ),
        );
    }

    let result = run_native_first_run(
        NativeFirstRunInput {
            model_path: model_path.clone(),
            runtime_hint: Some("auto".to_string()),
            prompt: "prompt that must not be echoed".to_string(),
            max_tokens: 4,
            upload: false,
        },
        &LlamaCppRuntime::new(runtime_path.clone(), "llama.cpp-test")
            .with_timeout(Duration::from_secs(5)),
    )
    .expect("llama.cpp no-display-prompt result");

    let args = std::fs::read_to_string(&args_path).expect("runtime args");
    assert!(args.contains("--no-display-prompt"));
    assert!(
        args.contains("--single-turn"),
        "first-run should exit after one generated response; args were {args:?}"
    );
    assert!(
        args.contains("--simple-io"),
        "first-run subprocess output should avoid terminal control UI; args were {args:?}"
    );
    assert!(
        args.contains("--perf"),
        "first-run should request llama.cpp timings for metrics; args were {args:?}"
    );
    if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") {
        assert!(
            args.contains("-ngl 999") || args.contains("--gpu-layers 999"),
            "Apple Silicon first-run should request Metal layer offload; args were {args:?}"
        );
    }
    assert!(!result
        .stdout_preview
        .contains("prompt that must not be echoed"));
    assert!(result.metrics.time_to_first_token_ms >= 900);

    let _ = std::fs::remove_file(runtime_path);
    let _ = std::fs::remove_file(model_path);
    let _ = std::fs::remove_file(args_path);
}

#[test]
fn llama_cpp_runtime_parses_modern_generation_summary() {
    let extension = if cfg!(windows) { "cmd" } else { "sh" };
    let runtime_dir = std::env::temp_dir().join(format!(
        "infergrade-native-command-runtime-modern-summary-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&runtime_dir).expect("runtime dir");
    let runtime_path = runtime_dir.join(format!("llama-cli.{extension}"));
    let model_path = runtime_dir.join("llama-model-modern-summary.gguf");
    std::fs::write(&model_path, b"fake model").expect("model file");

    if cfg!(windows) {
        write_executable(
            &runtime_path,
            "@echo off\r\necho generated token\r\necho [ Prompt: 196.0 t/s ^| Generation: 34.3 t/s ]\r\n",
        );
    } else {
        write_executable(
            &runtime_path,
            "#!/bin/sh\necho 'generated token'\necho '[ Prompt: 196.0 t/s | Generation: 34.3 t/s ]'\n",
        );
    }

    let error = run_native_first_run(
        NativeFirstRunInput {
            model_path: model_path.clone(),
            runtime_hint: Some("auto".to_string()),
            prompt: "hello".to_string(),
            max_tokens: 4,
            upload: false,
        },
        &LlamaCppRuntime::new(runtime_path.clone(), "llama.cpp-test")
            .with_timeout(Duration::from_secs(5)),
    )
    .expect_err("modern generation summary without an observed token count is rejected");

    assert_eq!(error.code(), "native_runtime_failed");
    assert!(error.message().contains("eval tokens"));

    let _ = std::fs::remove_dir_all(runtime_dir);
}

#[test]
fn llama_cpp_runtime_prefers_sibling_completion_binary_for_first_run() {
    let extension = if cfg!(windows) { "cmd" } else { "sh" };
    let runtime_dir = std::env::temp_dir().join(format!(
        "infergrade-native-command-runtime-completion-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&runtime_dir).expect("runtime dir");
    let cli_path = runtime_dir.join(format!("llama-cli.{extension}"));
    let completion_path = runtime_dir.join(format!("llama-completion.{extension}"));
    let marker_path = temp_path("llama-completion-marker", "txt");
    let model_path = temp_path("llama-model-completion", "gguf");
    std::fs::write(&model_path, b"fake model").expect("model file");

    if cfg!(windows) {
        write_executable(
            &cli_path,
            "@echo off\r\necho llama-cli should not be used\r\n",
        );
        write_executable(
            &completion_path,
            &format!(
                "@echo off\r\necho completion > \"{}\"\r\necho generated token\r\necho common_perf_print:        load time =    1200.00 ms 1>&2\r\necho common_perf_print:        eval time =     200.00 ms /     4 runs   (50.00 ms per token,    20.00 tokens per second) 1>&2\r\n",
                marker_path.display()
            ),
        );
    } else {
        write_executable(
            &cli_path,
            "#!/bin/sh\necho 'llama-cli should not be used'\n",
        );
        write_executable(
            &completion_path,
            &format!(
                "#!/bin/sh\necho completion > '{}'\necho 'generated token'\necho 'common_perf_print:        load time =    1200.00 ms' >&2\necho 'common_perf_print:        eval time =     200.00 ms /     4 runs   (50.00 ms per token,    20.00 tokens per second)' >&2\n",
                marker_path.display()
            ),
        );
    }

    let result = run_native_first_run(
        NativeFirstRunInput {
            model_path: model_path.clone(),
            runtime_hint: Some("auto".to_string()),
            prompt: "prompt that should stay private".to_string(),
            max_tokens: 4,
            upload: false,
        },
        &LlamaCppRuntime::new(cli_path.clone(), "llama.cpp-test")
            .with_timeout(Duration::from_secs(5)),
    )
    .expect("llama.cpp completion result");

    assert_eq!(
        std::fs::read_to_string(&marker_path)
            .expect("marker")
            .trim(),
        "completion"
    );
    assert_eq!(result.metrics.generated_tokens, 4);
    assert_eq!(result.metrics.decode_tokens_per_second, 20.0);

    let _ = std::fs::remove_file(cli_path);
    let _ = std::fs::remove_file(completion_path);
    let _ = std::fs::remove_file(marker_path);
    let _ = std::fs::remove_file(model_path);
    let _ = std::fs::remove_dir(runtime_dir);
}

#[test]
fn llama_cpp_runtime_redacts_prompt_echo_from_persisted_preview() {
    let extension = if cfg!(windows) { "cmd" } else { "sh" };
    let runtime_path = temp_path("llama-cli-prompt-echo", extension);
    let model_path = temp_path("llama-model-prompt-echo", "gguf");
    std::fs::write(&model_path, b"fake model").expect("model file");

    if cfg!(windows) {
        write_executable(
            &runtime_path,
            "@echo off\r\necho ^> PRIVATE_PROMPT_DO_NOT_SHOW_12345\r\necho generated token\r\necho llama_print_timings:        load time =     100.00 ms 1>&2\r\necho llama_print_timings:        eval time =     200.00 ms /     4 runs   (50.00 ms per token,    20.00 tokens per second) 1>&2\r\n",
        );
    } else {
        write_executable(
            &runtime_path,
            "#!/bin/sh\necho '> PRIVATE_PROMPT_DO_NOT_SHOW_12345'\necho 'generated token'\necho 'llama_print_timings:        load time =     100.00 ms' >&2\necho 'llama_print_timings:        eval time =     200.00 ms /     4 runs   (50.00 ms per token,    20.00 tokens per second)' >&2\n",
        );
    }

    let result = run_native_first_run(
        NativeFirstRunInput {
            model_path: model_path.clone(),
            runtime_hint: Some("auto".to_string()),
            prompt: "PRIVATE_PROMPT_DO_NOT_SHOW_12345".to_string(),
            max_tokens: 4,
            upload: false,
        },
        &LlamaCppRuntime::new(runtime_path.clone(), "llama.cpp-test")
            .with_timeout(Duration::from_secs(5)),
    )
    .expect("prompt echo should be redacted");

    assert!(!result
        .stdout_preview
        .contains("PRIVATE_PROMPT_DO_NOT_SHOW_12345"));
    assert!(result.stdout_preview.contains("[redacted prompt]"));

    let _ = std::fs::remove_file(runtime_path);
    let _ = std::fs::remove_file(model_path);
}

#[test]
fn native_command_runtime_requires_metric_envelope() {
    let extension = if cfg!(windows) { "cmd" } else { "sh" };
    let runtime_path = temp_path("runtime-no-metrics", extension);
    let model_path = temp_path("model-no-metrics", "gguf");
    std::fs::write(&model_path, b"fake model").expect("model file");

    if cfg!(windows) {
        write_executable(&runtime_path, "@echo off\r\necho no metrics\r\n");
    } else {
        write_executable(&runtime_path, "#!/bin/sh\necho no metrics\n");
    }

    let error = run_native_first_run(
        NativeFirstRunInput {
            model_path: model_path.clone(),
            runtime_hint: None,
            prompt: "hello".to_string(),
            max_tokens: 9,
            upload: false,
        },
        &NativeCommandRuntime::new(runtime_path.clone(), "fake-native-runtime"),
    )
    .expect_err("missing metric envelope rejected");

    assert_eq!(error.code(), "native_runtime_failed");
    assert!(error.message().contains("metric envelope"));

    let _ = std::fs::remove_file(runtime_path);
    let _ = std::fs::remove_file(model_path);
}

#[test]
fn native_command_runtime_times_out_and_redacts_sensitive_previews() {
    let extension = if cfg!(windows) { "cmd" } else { "sh" };
    let runtime_path = temp_path("runtime-timeout", extension);
    let model_path = temp_path("model-timeout", "gguf");
    std::fs::write(&model_path, b"fake model").expect("model file");
    std::env::set_var("INFERGRADE_NATIVE_TEST_TOKEN", "igrt_timeout_secret_value");

    if cfg!(windows) {
        write_executable(
            &runtime_path,
            "@echo off\r\necho Authorization: Bearer igrt_timeout_secret_value\r\nping -n 3 127.0.0.1 > nul\r\n",
        );
    } else {
        write_executable(
            &runtime_path,
            "#!/bin/sh\necho 'Authorization: Bearer igrt_timeout_secret_value'\nsleep 2\n",
        );
    }

    let error = run_native_first_run(
        NativeFirstRunInput {
            model_path: model_path.clone(),
            runtime_hint: None,
            prompt: "hello".to_string(),
            max_tokens: 9,
            upload: false,
        },
        &NativeCommandRuntime::new(runtime_path.clone(), "fake-native-runtime")
            .with_timeout(Duration::from_millis(50)),
    )
    .expect_err("timeout rejected");

    assert_eq!(error.code(), "native_runtime_failed");
    assert!(error.message().contains("timed out"));
    assert!(!error.message().contains("igrt_timeout_secret_value"));

    std::env::remove_var("INFERGRADE_NATIVE_TEST_TOKEN");
    let _ = std::fs::remove_file(runtime_path);
    let _ = std::fs::remove_file(model_path);
}

#[test]
fn native_command_runtime_redacts_nonzero_failure_previews() {
    let extension = if cfg!(windows) { "cmd" } else { "sh" };
    let runtime_path = temp_path("runtime-secret-failure", extension);
    let model_path = temp_path("model-secret-failure", "gguf");
    std::fs::write(&model_path, b"fake model").expect("model file");
    std::env::set_var("INFERGRADE_NATIVE_TEST_TOKEN", "igrt_failure_secret_value");

    if cfg!(windows) {
        write_executable(
            &runtime_path,
            "@echo off\r\necho Authorization: Bearer igrt_failure_secret_value\r\necho x-access-token=igrt_failure_secret_value 1>&2\r\nexit /b 7\r\n",
        );
    } else {
        write_executable(
            &runtime_path,
            "#!/bin/sh\necho 'Authorization: Bearer igrt_failure_secret_value'\necho 'x-access-token=igrt_failure_secret_value' >&2\nexit 7\n",
        );
    }

    let error = run_native_first_run(
        NativeFirstRunInput {
            model_path: model_path.clone(),
            runtime_hint: None,
            prompt: "hello".to_string(),
            max_tokens: 9,
            upload: false,
        },
        &NativeCommandRuntime::new(runtime_path.clone(), "fake-native-runtime"),
    )
    .expect_err("nonzero runtime exit rejected");

    assert_eq!(error.code(), "native_runtime_failed");
    assert!(error.message().contains("exited with code"));
    assert!(!error.message().contains("igrt_failure_secret_value"));
    assert!(error.message().contains("[redacted sensitive output line]"));

    std::env::remove_var("INFERGRADE_NATIVE_TEST_TOKEN");
    let _ = std::fs::remove_file(runtime_path);
    let _ = std::fs::remove_file(model_path);
}

#[test]
fn native_command_runtime_rejects_metric_values_that_do_not_fit_contract() {
    let extension = if cfg!(windows) { "cmd" } else { "sh" };
    let runtime_path = temp_path("runtime-bad-metrics", extension);
    let model_path = temp_path("model-bad-metrics", "gguf");
    std::fs::write(&model_path, b"fake model").expect("model file");

    if cfg!(windows) {
        write_executable(
            &runtime_path,
            "@echo off\r\necho INFERGRADE_NATIVE_FIRST_RUN_METRICS {\"load_time_ms\":1,\"time_to_first_token_ms\":1,\"decode_tokens_per_second\":2.0,\"generated_tokens\":4294967296,\"peak_memory_bytes\":null}\r\n",
        );
    } else {
        write_executable(
            &runtime_path,
            "#!/bin/sh\necho 'INFERGRADE_NATIVE_FIRST_RUN_METRICS {\"load_time_ms\":1,\"time_to_first_token_ms\":1,\"decode_tokens_per_second\":2.0,\"generated_tokens\":4294967296,\"peak_memory_bytes\":null}'\n",
        );
    }

    let error = run_native_first_run(
        NativeFirstRunInput {
            model_path: model_path.clone(),
            runtime_hint: None,
            prompt: "hello".to_string(),
            max_tokens: 9,
            upload: false,
        },
        &NativeCommandRuntime::new(runtime_path.clone(), "fake-native-runtime"),
    )
    .expect_err("oversized generated token count rejected");

    assert_eq!(error.code(), "native_runtime_failed");
    assert!(error.message().contains("generated_tokens"));
    assert!(error.message().contains("too large"));

    let _ = std::fs::remove_file(runtime_path);
    let _ = std::fs::remove_file(model_path);
}

#[test]
fn selected_cuda_runtime_requests_gpu_and_requires_nonzero_cuda_offload() {
    let extension = if cfg!(windows) { "cmd" } else { "sh" };
    let root = temp_path("selected-cuda-offload", "dir");
    std::fs::create_dir_all(root.join("llama.cpp")).expect("cache directory");
    let runtime_path = root.join(format!("llama-cli.{extension}"));
    let args_path = root.join("args.txt");
    let model_path = root.join("model.gguf");
    std::fs::write(&model_path, b"fake model").expect("model");
    std::fs::write(
        root.join("llama.cpp/selected_runtime.json"),
        serde_json::to_vec(&serde_json::json!({
            "runtime_id": "cuda-selected-test", "accelerator": "cuda",
            "binaries": {"cli": runtime_path}
        }))
        .unwrap(),
    )
    .expect("selection");
    let previous = std::env::var_os("INFERGRADE_RUNTIME_CACHE_DIR");
    std::env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &root);
    for fit_supported in [false, true] {
        for (index, log, accepted) in [
        (0, "load: using device CUDA0 (NVIDIA test)\nload_tensors: offloaded 3/3 layers to GPU", true),
        (1, "load_tensors: CUDA0 model buffer size = 32 MiB\nload_tensors: offloaded 2/3 layers to GPU", true),
        (2, "load: using device CPU\nload_tensors: offloaded 0/3 layers to GPU", false),
        (3, "load: using device CUDA0 (NVIDIA test)\nload_tensors: offloaded 0/3 layers to GPU", false),
        (4, "load_tensors: CPU model buffer size = 32 MiB\nload_tensors: offloaded 3/3 layers to GPU", false),
    ] {
        let timings = "llama_print_timings: load time = 100.00 ms\nllama_print_timings: eval time = 200.00 ms / 4 runs (50.00 ms per token, 20.00 tokens per second)";
        let body = if cfg!(windows) {
            let echoes = format!("{log}\n{timings}").lines().map(|line| format!("echo {line} 1>&2\r\n")).collect::<String>();
            format!("@echo off\r\necho %* > \"{}\"\r\necho generated token\r\n{echoes}", args_path.display())
        } else {
            format!("#!/bin/sh\nprintf '%s\\n' \"$*\" > '{}'\necho 'generated token'\nprintf '%s\\n' '{log}\n{timings}' >&2\n", args_path.display())
        };
        let body = if fit_supported {
            if cfg!(windows) {
                body.replacen("@echo off\r\n", "@echo off\r\nif \"%~1\"==\"--help\" (echo --fit [on/off] & exit /b 0)\r\n", 1)
            } else {
                body.replacen("#!/bin/sh\n", "#!/bin/sh\nif [ \"$1\" = \"--help\" ]; then echo '--fit [on/off]'; exit 0; fi\n", 1)
            }
        } else { body };
        write_executable(&runtime_path, &body);
        let result = run_native_first_run(
            NativeFirstRunInput {
                model_path: model_path.clone(), runtime_hint: Some("auto".into()),
                prompt: "hello".into(), max_tokens: 4, upload: false,
            },
            &LlamaCppRuntime::resolve(None).expect("selected CUDA runtime")
                .with_timeout(Duration::from_secs(5)),
        );
        let args = std::fs::read_to_string(&args_path).expect("recorded args");
        if fit_supported {
            assert!(args.contains("--fit on"), "CUDA selection did not fit: {args}");
            assert!(!args.contains("-ngl"), "forced layers disable fitting: {args}");
        } else {
            assert!(args.contains("-ngl 999"), "legacy CUDA selection did not request GPU: {args}");
        }
        assert!(args.contains("--log-verbosity 4"), "missing CUDA evidence logs: {args}");
        if accepted {
            assert!(result.is_ok(), "case {index} should accept observed CUDA offload: {result:?}");
        } else {
            let error = result.expect_err("CPU or zero-layer fallback must fail").to_string();
            assert!(error.contains("CUDA"), "case {index}: {error}");
        }
    }
    }
    // Generated stdout must not supply CUDA proof: the same proof lines printed on stdout,
    // with only CPU diagnostics on stderr, are refused. Kept in this test because it owns the
    // INFERGRADE_RUNTIME_CACHE_DIR override.
    let cpu_log = "load: using device CPU\nload_tensors: offloaded 0/3 layers to GPU";
    let spoof = "load: using device CUDA0 (NVIDIA test)\nload_tensors: offloaded 3/3 layers to GPU";
    let timings = "llama_print_timings: load time = 100.00 ms\nllama_print_timings: eval time = 200.00 ms / 4 runs (50.00 ms per token, 20.00 tokens per second)";
    let body = if cfg!(windows) {
        let out = spoof
            .lines()
            .map(|line| format!("echo {line}\r\n"))
            .collect::<String>();
        let err = format!("{cpu_log}\n{timings}")
            .lines()
            .map(|line| format!("echo {line} 1>&2\r\n"))
            .collect::<String>();
        format!(
            "@echo off\r\necho %* > \"{}\"\r\n{out}{err}",
            args_path.display()
        )
    } else {
        format!("#!/bin/sh\nprintf '%s\\n' \"$*\" > '{}'\nprintf '%s\\n' '{spoof}'\nprintf '%s\\n' '{cpu_log}\n{timings}' >&2\n", args_path.display())
    };
    write_executable(&runtime_path, &body);
    let spoofed = run_native_first_run(
        NativeFirstRunInput {
            model_path: model_path.clone(),
            runtime_hint: Some("auto".into()),
            prompt: "hello".into(),
            max_tokens: 4,
            upload: false,
        },
        &LlamaCppRuntime::resolve(None)
            .expect("selected CUDA runtime")
            .with_timeout(Duration::from_secs(5)),
    );
    let error = spoofed
        .expect_err("CUDA proof printed on stdout must not be accepted")
        .to_string();
    assert!(error.contains("CUDA"), "stdout CUDA proof: {error}");
    match previous {
        Some(value) => std::env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", value),
        None => std::env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR"),
    }
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn llama_cpp_first_run_ignores_timings_printed_on_stdout() {
    let extension = if cfg!(windows) { "cmd" } else { "sh" };
    let runtime_path = temp_path("llama-cli-stdout-timings", extension);
    let model_path = temp_path("llama-model-stdout-timings", "gguf");
    std::fs::write(&model_path, b"fake model").expect("model file");
    // A complete, valid-looking perf block on stdout only; stderr carries no timing diagnostics.
    if cfg!(windows) {
        write_executable(
            &runtime_path,
            "@echo off\r\necho generated token\r\necho llama_print_timings:        load time =     100.00 ms\r\necho llama_print_timings:        eval time =     200.00 ms /     4 runs   (50.00 ms per token, 20.00 tokens per second)\r\necho llama_print_timings:       total time =     300.00 ms /     8 tokens\r\necho main: loading model 1>&2\r\n",
        );
    } else {
        write_executable(
            &runtime_path,
            "#!/bin/sh\necho 'generated token'\necho 'llama_print_timings:        load time =     100.00 ms'\necho 'llama_print_timings:        eval time =     200.00 ms /     4 runs   (50.00 ms per token, 20.00 tokens per second)'\necho 'llama_print_timings:       total time =     300.00 ms /     8 tokens'\necho 'main: loading model' >&2\n",
        );
    }
    let error = run_native_first_run(
        NativeFirstRunInput {
            model_path: model_path.clone(),
            runtime_hint: Some("auto".to_string()),
            prompt: "hello".to_string(),
            max_tokens: 4,
            upload: false,
        },
        &LlamaCppRuntime::new(runtime_path.clone(), "llama.cpp-test")
            .with_timeout(Duration::from_secs(5)),
    )
    .expect_err("timings printed only on stdout are not llama.cpp diagnostics");
    assert_eq!(error.code(), "native_runtime_failed");
    assert!(
        error.message().contains("eval tokens"),
        "{}",
        error.message()
    );
    let _ = std::fs::remove_file(runtime_path);
    let _ = std::fs::remove_file(model_path);
}

#[test]
fn llama_cpp_first_run_stdout_cannot_change_stderr_timings() {
    let extension = if cfg!(windows) { "cmd" } else { "sh" };
    let runtime_path = temp_path("llama-cli-stdout-override", extension);
    let model_path = temp_path("llama-model-stdout-override", "gguf");
    std::fs::write(&model_path, b"fake model").expect("model file");
    // stdout carries generated text that looks like timing lines; stderr carries the real eval line
    // and no load-time line, so load time must fall back to elapsed time rather than come from stdout.
    if cfg!(windows) {
        write_executable(
            &runtime_path,
            "@echo off\r\nping -n 2 127.0.0.1 > nul\r\necho llama_print_timings:        load time =       1.00 ms\r\necho llama_print_timings:        eval time =       1.00 ms /    99 runs   (0.01 ms per token, 99000.00 tokens per second)\r\necho llama_print_timings:        eval time =     200.00 ms /     4 runs   (50.00 ms per token, 20.00 tokens per second) 1>&2\r\n",
        );
    } else {
        write_executable(
            &runtime_path,
            "#!/bin/sh\nsleep 1\necho 'llama_print_timings:        load time =       1.00 ms'\necho 'llama_print_timings:        eval time =       1.00 ms /    99 runs   (0.01 ms per token, 99000.00 tokens per second)'\necho 'llama_print_timings:        eval time =     200.00 ms /     4 runs   (50.00 ms per token, 20.00 tokens per second)' >&2\n",
        );
    }
    let result = run_native_first_run(
        NativeFirstRunInput {
            model_path: model_path.clone(),
            runtime_hint: Some("auto".to_string()),
            prompt: "hello".to_string(),
            max_tokens: 4,
            upload: false,
        },
        &LlamaCppRuntime::new(runtime_path.clone(), "llama.cpp-test")
            .with_timeout(Duration::from_secs(5)),
    )
    .expect("stderr timings remain valid evidence");
    assert_eq!(result.metrics.generated_tokens, 4);
    assert_eq!(result.metrics.decode_tokens_per_second, 20.0);
    assert_ne!(
        result.metrics.load_time_ms, 1,
        "load time must not come from generated stdout"
    );
    let _ = std::fs::remove_file(runtime_path);
    let _ = std::fs::remove_file(model_path);
}

#[test]
fn llama_cpp_first_run_uses_supported_fit_and_fixed_context() {
    let extension = if cfg!(windows) { "cmd" } else { "sh" };
    let runtime_path = temp_path("fit-supported", extension);
    let model_path = temp_path("fit-model", "gguf");
    let args_path = temp_path("fit-args", "txt");
    std::fs::write(&model_path, b"fake model").expect("model");
    let body = if cfg!(windows) {
        format!("@echo off\r\nif \"%~1\"==\"--help\" (echo --fit [on/off] & exit /b 0)\r\necho %* > \"{}\"\r\necho generated token\r\necho llama_print_timings: eval time = 200.00 ms / 4 runs (50.00 ms per token, 20.00 tokens per second) 1>&2\r\n", args_path.display())
    } else {
        format!("#!/bin/sh\nif [ \"$1\" = \"--help\" ]; then echo '--fit [on/off]'; exit 0; fi\nprintf '%s\\n' \"$*\" > '{}'\necho 'generated token'\necho 'llama_print_timings: eval time = 200.00 ms / 4 runs (50.00 ms per token, 20.00 tokens per second)' >&2\n", args_path.display())
    };
    write_executable(&runtime_path, &body);
    let result = run_native_first_run(
        NativeFirstRunInput {
            model_path: model_path.clone(),
            runtime_hint: Some("auto".into()),
            prompt: "hello".into(),
            max_tokens: 4,
            upload: false,
        },
        &LlamaCppRuntime::new(runtime_path.clone(), "fit-test")
            .with_timeout(Duration::from_secs(5)),
    )
    .expect("supported fitting first run");
    let args = std::fs::read_to_string(&args_path).expect("recorded args");
    assert!(
        args.contains("--fit on"),
        "missing automatic fitting: {args}"
    );
    assert!(args.contains("-c 4096"), "missing fixed context: {args}");
    assert!(
        !args.contains("-ngl"),
        "forced layers disable fitting: {args}"
    );
    assert_eq!(result.metrics.generated_tokens, 4);
    let _ = std::fs::remove_file(runtime_path);
    let _ = std::fs::remove_file(model_path);
    let _ = std::fs::remove_file(args_path);
}
