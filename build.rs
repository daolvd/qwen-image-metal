use std::{env, path::PathBuf, process::Command};

fn run(command: &mut Command) {
    let status = command
        .status()
        .unwrap_or_else(|error| panic!("{command:?}: {error}"));
    assert!(status.success(), "{command:?} exited with {status}");
}

fn main() {
    assert_eq!(
        env::var("TARGET").as_deref(),
        Ok("aarch64-apple-darwin"),
        "qwen-omni-metal requires arm64 macOS"
    );
    for path in [
        "shaders",
        "vendor/CMakeLists.txt",
        "vendor/flash-attention",
        "tests/metal_flash_attention.cpp",
        "vendor/stable-diffusion.cpp/ggml/cmake",
        "vendor/stable-diffusion.cpp/ggml/CMakeLists.txt",
        "vendor/sd_phase_shim.h",
        "vendor/sd_phase_shim.cpp",
        "vendor/stable-diffusion.cpp/src",
        "vendor/stable-diffusion.cpp/include",
        "vendor/stable-diffusion.cpp/CMakeLists.txt",
        "vendor/stable-diffusion.cpp/ggml/src",
        "vendor/stable-diffusion.cpp/ggml/include",
        ".gitmodules",
    ] {
        println!("cargo:rerun-if-changed={path}");
    }
    println!("cargo:rerun-if-env-changed=QWEN_BUILD_JOBS");

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());

    // Compile pure Metal shaders -> $OUT_DIR/qwen_dit.metallib (0 ms runtime shader compile)
    let air_path = out_dir.join("qwen_dit.air");
    let metallib_path = out_dir.join("qwen_dit.metallib");
    run(Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal",
            "-O3",
            "-ffast-math",
            "-std=metal4.0",
            "-I",
            "shaders",
            "-c",
            "shaders/qwen_dit.metal",
            "-o",
        ])
        .arg(&air_path));
    run(Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .arg(&air_path)
        .arg("-o")
        .arg(&metallib_path));

    let native = out_dir.join("native");
    if !native.join("build.ninja").exists() {
        run(Command::new("cmake")
            .args(["-S", "vendor", "-B"])
            .arg(&native)
            .args([
                "-G",
                "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_OSX_ARCHITECTURES=arm64",
                "-DCMAKE_C_FLAGS=-mcpu=apple-m3",
                "-DCMAKE_CXX_FLAGS=-mcpu=apple-m3",
                "-DBUILD_SHARED_LIBS=OFF",
                "-DSD_BUILD_EXAMPLES=OFF",
                "-DSD_OPENSSL=OFF",
                "-DSD_SERVER_BUILD_FRONTEND=OFF",
                "-DSD_WEBP=OFF",
                "-DSD_WEBM=OFF",
                "-DSD_METAL=ON",
                "-DGGML_METAL=ON",
                "-DGGML_METAL_EMBED_LIBRARY=ON",
                "-DGGML_METAL_NDEBUG=ON",
                "-DGGML_OPENMP=OFF",
            ]));
    }
    run(Command::new("cmake").arg("--build").arg(&native).args([
        "--target",
        "qwen-phase-shim",
        "--parallel",
        &env::var("QWEN_BUILD_JOBS").unwrap_or_else(|_| "4".into()),
    ]));
    for dir in [
        "",
        "upstream",
        "upstream/ggml/src",
        "upstream/ggml/src/ggml-metal",
        "upstream/ggml/src/ggml-blas",
    ] {
        println!(
            "cargo:rustc-link-search=native={}",
            native.join(dir).display()
        );
    }
    for lib in [
        "qwen-phase-shim",
        "stable-diffusion",
        "ggml",
        "ggml-cpu",
        "ggml-blas",
        "ggml-metal",
        "ggml-base",
    ] {
        println!("cargo:rustc-link-lib=static={lib}");
    }
    println!("cargo:rustc-link-lib=dylib=c++");
    for framework in [
        "Metal",
        "Foundation",
        "MetalKit",
        "MetalPerformanceShaders",
        "Accelerate",
    ] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}
