# Distributed `llama.cpp` Setup: Docker Container CUDA Master + Android Vulkan RPC Workers

This guide covers building the custom CUDA + RPC container on a server with a CUDA enabled GPU and compiling the Vulkan-accelerated RPC worker on Android phones via Termux.

> **Important:** `llama.cpp`'s RPC protocol is strictly commit-locked. The Docker container and every Android phone worker must be compiled from the **exact same `llama.cpp` git commit hash**. This guide details how to syncronize `llama.cpp` between both kinds of devices.

## Tools & Concepts:

### Termux
An Android terminal emulator and linux environment that lets users run native command line tools, compilers, and background services on an Android phone.

### $PREFIX
#### Termux Concept
Termux's root installation directory path (`/data/data/com.termux/files/user`), where Termux packages, headers, libraries, and configuration files live instead of within spreadout Linux directories.

### `llama-server` & `llama.cpp`
#### The Coordination Server and Phone Program Combination
An open-source C/C++ inference engine for running quantized LLMs (`.gguf` files) efficiently across CPUs and GPUs. `llama-server`  provides a HTTP/chat API and coordinates distributed execution across RPC Workers.

### RPC Worker
#### Used in the `ggml-rpc-server` on the distributed phones
A lightweight network service that exposes a devices compute backend (mobile GPU, CPU, etc...) over TCP so a coordination server (in this case `llama-server`) can offload LLM model layers and tensor operations across the network.

### Docker
#### Runs the Coordination Server
A containerization platform that packages an application (in this case `llama-server`) and its dependencies into an isolalted, reproducible image so it runs consistently on a host system.

### Shader 
#### Small GPU Program
Tells the GPU how to process data in parallel across thousands of threads at once.

### Vulkan
#### Graphics Compute API
A low-overhead, cross-platform graphics and compute API.

### Mesa Turnip
#### `mesa-vulcan-icd-freedreno`
An open-source Vulkan driver implementation for Qualcomm Adreno GPUs (commonly found in Android phones) that's an alternative to stock vendor drivers that may have shader or compute bugs. Either the stock or open-source drivers can be used.

### SPIR-V
#### Binary Intermediate Language
Used for graphics and compute shaders in APIs like Vulkan and OpenCL to compile shaders into SPIR-V bytecode. This bytecode is then used by Vulkan to run the desired operations.

### SPIRV-Headers
Provides the definitions, opcodes, and C/C++ headers that describe the SPIR-V format so tools and libraries can generate/validate SPIR-V modules.

### `shaderc`
Googles Library and toolchain collection for compiling shaders.

### `glslc
#### SPIR-V Compiler
Compiles shader source code into SPIR-V binaries so Vulkan can load them into a compute pipeline. `shaderc` contains `glslc`.

### `ggml-vulkan`
#### Backend Instruction Translator
Translates neural network operations into Vulkan compute shaders and buffers to run on GPUs. `ggml-vulkan` consumes the SPIR-V bytecode to run the desired operations.

### CMake
#### Cross Platform Build Configuration Tool
Inspects the system and compiler options (Denoted with `-D...` flags) to generate build files for a chosen build backend.

---

## Part 1: Docker Container Master Setup

### 1. Create the Models Dataset and Download `.gguf` Weights
1. In the TrueNAS UI, go to **Datasets**, select the desired pool to store models, and create a dataset structure there..
2. Open the TrueNAS **Shell** (or SSH in), elevate to `root`, and navigate to the desired pool:
   ```bash
   sudo -i
   cd /mnt/{dataset}/{structure}/{made}/{during}/{step}/{1.1}
   ```
- `sudo -i` gives the active terminal session **root permissions** to execute commands.
- `cd` **moves** the terminal session into the inputted directory.
3. **Download** your quantized `.gguf` model(s) and set world-readable **permissions** so the container can traverse the directories properly (below are example models but any .gguf models can be used assuming the hardware can handle it):
   ```bash
   # Lightweight 1B model (~771 MB) for testing single-phone connectivity
   wget -O Llama-3.2-1B-Instruct-Q4_K_M.gguf https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf

   # Full 30B MoE model (~18 GB) for multi-phone cluster inference
   wget -O Qwen3-30B-A3B-Q4_K_M.gguf https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf

   # Allow container user traversal and read access
   chmod -R a+rX /mnt/app_pool/phone-llama
   ```
- `wget` **downloads** a file from the inputted url. The `-O` flag specifies the **name** of the file being downloaded.
- `chmod` gives **permissions** to the inputted directory. The `-R` flag applies the permissions **recursively** to each file/directory within the inputted directory. The `a+rw` flag gives all users **read** and **write** permissions. 

### 2. Build the Custom `llama-rpc-cuda` Docker Image
The official `ghcr.io/ggml-org/llama.cpp:server-cuda` image **does not** include RPC support (`-DGGML_RPC=ON`) and can fail CUDA forward-compatibility checks on TrueNAS drivers. **Build a local image** targeted to the CUDA enabled GPU:

```bash
mkdir -p /mnt/{dataset}/{structure}/{made}/{during}/{step}/{1.1}/build && cd /mnt/{dataset}/{structure}/{made}/{during}/{prta}/{1.1}/build

cat << 'EOF' > Dockerfile
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04
RUN apt-get update && apt-get install -y git cmake build-essential
RUN git clone --depth 1 https://github.com/ggml-org/llama.cpp /app && cd /app && \
    cmake -B build \
      -DGGML_CUDA=ON \
      -DGGML_RPC=ON \
      -DBUILD_SHARED_LIBS=OFF \
      -DCMAKE_CUDA_ARCHITECTURES={desired target compute capability} && \
    cmake --build build --config Release -j $(nproc) --target llama-server
ENTRYPOINT ["/app/build/bin/llama-server"]
EOF

docker build -t llama-rpc-cuda:latest .
```
- `mkdir` **makes** the inputted **directory** where the current terminal session lives. The `-p` flag **creates** any necessary **parent directories** that are not already created to accomplish the full inputted directory.
- `cat << 'EOF' > Dockerfile` denotes the beginning of a "heredoc" where everything between this line and the `EOF` line are **written into a file** named `Dockerfile`.
- `FROM` sets the **base Docker image** to be used and modified.
- `RUN` **runs commands** within the base docker image. Here the commands `apt-get update` and `apt-get install` **update** the Docker image and **install** the inputted **programs** `git`, `cmake`, `build-essential`. These tools will be used to clone a git repository and generate the custom build. The `-y` flag inputs "YES" when the `apt-get install` commands asks for user input.
- `RUN` runs commands like the previous line. The `git clone` command **downloads** the **repository** at the inputted URL into the inputted directory. The `--depth 1` flag specifies to download only the **latest commit** from the repository.
- `cmake -B build` generates the **custom build** in a new `build` directory with the `-B` flag. The **flags** below it are **changes** being made in the build process. The `-DGGML_CUDA=ON` argument enables CUDA GPU acceleration, the `DGGML_RPC=ON` argument enables the GGMP RPC backend, allowing `llama.cpp` to offload layers of an LLM to a remote GPU over the network, the `-DBUILD_SHARED_LIBS=OFF` argument statically links everything in the final binary so there are no `.so` files that need to be copied seperatly during runtime. The `DCMAKE_CUDA_ARCHITECTURES={desired target compute capability}` argument enables the targeted compute capability corresponding to the desired GPU. For example "86" corresponds to NVIDIA RTX 3000 series GPUs. **To find other target compute capability** inputs, reference the **official NVIDIA lookup table** at "https://developer.nvidia.com/cuda/gpus".
- `cmake --build build --config Release -j $(nproc) --target llama-server` **complies** the release mode to use all available CPU cores, while building only the `llama-server` HTTP target.
- `ENTRYPOINT ["/app/build/bin/llama-server"]` sets the containers **default command**. This **starts** the `llama-server` right when the `docker run` command is ran on the host TrueNAS system.
- `docker build -t llama-rpc-cuda:latest` **builds a docker image** and calls it "llama-rpc-cuda and gives it a tag "latest" using the `-t` flag."

### 3. Record the Exact `llama.cpp` Commit Hash
Run the built binary to **get** its **git commit hash**. This exact hash will be checked out on every phone:
```bash
docker run --rm llama-rpc-cuda:latest --version
```
- `docker run` **Creates a container** from the image that was made in part 1 step 2 (llama-rpc-cuda:latest). The `--rm` flag removes the containers filesystem when it exits, and the `--version` argument outputs the build version and exits immediately.

**Copy the commit hash** printed in the `version: XXXX (COMMIT_HASH)` format.

---

## Part 2: Android Phone Worker Setup (Termux + Vulkan)

Install **Termux** from F-Droid or GitHub (avoid the outdated Google Play Store build), then run the steps below on each phone.

### 1. Enable Wake Lock and Optional SSH Access
Keeping a **wake lock** prevents Android from throttling the CPU/GPU or killing the network socket while the screen is off:
```bash
termux-wake-lock
pkg update && pkg upgrade -y

# Optional: Enable SSH (port 8022) to run the remaining commands from a PC
pkg install -y openssh termux-services
```
Restart the phone
```bash
passwd
sshd
whoami
ip addr show wlan0 | grep "inet "
```
- `termux-wake-lock` starts a **wake lock** on the phone.
- `pkg update && pkg upgrade -y` are 2 commands to **retrive** and **apply updates** to the phones packages. The `-y` flag works the same as previously.
- `pkg install -y openssh` **installs ssh and termux-services** on the phone. This is recommended so that the commands listed here can be copied and pasted into the SSH instance without manually typing them on each phone. `termux-services`
- `passwd` is an `openssh` command that prompts the user to input a password to be used as the **users password** when SSHing into the phone from a client PC.
- `sshd` **begins** the **SSH** daemon on the phone.
- `whoami` displays the phones **default username**. This will be the user used by SSH.
- `ip addr show wlan0` outputs the **IP address** tied to the wireless NIC within the phone to the terminal. `grep "inet "` outputs the line "inet " is found in. This line will include an IP address that can be used to remotely access the phone.  

The phone can be remotely accessed via the following SSH command on a client PC:
```
ssh -p 8022 {IP address outputted on the phone}@{output of the whoami command}
```
- `ssh` allows whatever computer you run it on to remote into another computer (in this case the phones). The `-p` argument specifies a port number. Normally `ssh` uses port number 22 by default; however, termux uses port 8022 for `ssh`.

From now on, any commands to be ran on the phone can be ran within the SSH instance on the client PC instead.

### 2. Install Build Tools, Vulkan Packages, and Mesa Turnip Driver
Qualcomm's stock Android Adreno Vulkan driver crashes with `vk::Device::createComputePipeline: ErrorUnknown` on `Q4_K` quantized shaders. Installing Termux's open-source **Mesa Turnip** driver (`mesa-vulkan-icd-freedreno`) resolves this while keeping full GPU acceleration:
```bash
pkg install -y git cmake clang ninja vulkan-headers vulkan-loader-android python x11-repo
pkg install -y mesa-vulkan-icd-freedreno
```
>*(Note: If a phone uses a non-Qualcomm GPU such as ARM Mali or Samsung Xclipse, skip `mesa-vulkan-icd-freedreno` and use the stock Android Vulkan loader in Step 5.)*

- `pkg install -y git cmake clang ninja vulkan-headers vulkan-loader-android python x11-repo` **installs git, CMake, clang, ninja, vulkan-headers, vulkan-loader-android, python, x11-repo, and mesa-vulkan-icd-freedreno** on the phone.


### 3. Build `glslc` and Install `SPIRV-Headers`
`ggml-vulkan` requires `glslc` to compile shaders and the standalone `SPIRV-Headers` CMake configuration:
```bash
git clone https://github.com/google/shaderc.git ~/shaderc
cd ~/shaderc && ./utils/git-sync-deps
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSHADERC_SKIP_TESTS=ON
cmake --build build --target glslc_exe -j$(nproc)

# Install header-only SPIRV-Headers into Termux $PREFIX so CMake finds it
cd ~/shaderc/third_party/spirv-headers
cmake -B build -DCMAKE_INSTALL_PREFIX=$PREFIX
cmake --install build
```
- The `git clone` command **downloads** the **repository** at the inputted URL into the inputted directory.
- `cd` moves the terminal session into the the inputted directory. Right after moving the terminal session, `./utils/git-sync-deps` runs `git-sync-deps` as an executable to populate `~/shaderc/third_party/` with matching versions of shaderc's dependencies (like `SPIRV-Headers` and SPIRV-Tools).
- `cmake` here configures the `shaderc` build system to compile `glslc`. The `-B` argument sets the build directory to the inputted directory (build). The `-G Ninja` argument chooses "Ninja" as the build generator since it tends to run faster on mobile CPUs. The `-DCMAKE_BUILD_TYPE=Release` argument optimizes CMake to use less space. The `-DSHADERC_SKIP_TESTS=ON` argument tells `scaderc` to skip building tests during compilation.
- The next `cmake` command **compiles** the `glslc` binary using the configurations set in the previous CMake command with `--build` (invokes the Ninja build tool, and sets both the `-DCMAKE_BUILD_TYPE=Release` `DSHADERC_SKIP_TESTS=ON` arguments). `build` points to the previously set build directory. `--target glslc_exe` only builds the `glslc_exe` target instead of compling every libary, tool, or test in `shaderc`. `$(nproc)` allows Ninja to run parallel jobs by passing `-j` in.

These optimizations are very helpful. Compiling `glslc` takes quite a while. They can technically be skipped; however, it is not recommended to do so.

- `cd` moves the terminal session into the inputted directory. Here it is placing the terminal to run cmake.
- `cmake -B build`, like before, conifigures a `cmake` build in the build subdirectory. The `-DCMAKE_INSTALL_PREFIX` argument is being set to `$PREFIX` (Termux'x main installation prefix `/data/data/com.termux/files/usr`). 
- `cmake --install build` Copies the headers and CMake metadata from `build` into the `$PREFIX` directory.

### 4. Clone `llama.cpp`, Apply Android Vulkan Fix, and Compile `ggml-rpc-server`
Two Termux-specific adjustments are required so `ggml-rpc-server` compiles and runs without crashing:
1. **Disable `buffer_device_address`:** Android's Vulkan loader leaves `vkGetBufferDeviceAddress` null on Adreno devices, causing a `SIGSEGV` at `0x0` during model buffer allocation.
2. **Set `Vulkan_INCLUDE_DIR=$PREFIX/include/c++/v1`:** Prevents Termux's Clang 21 from searching C headers before C++ `libc++` headers.

Replace `COMMIT_HASH` below with the exact commit hash from Part 1, Step 3:
```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp
git fetch --depth 50 origin master
git checkout {COMMIT_HASH}

# Disable buffer_device_address to prevent Android Vulkan null-pointer segfaults
python3 -c '
import re
p = "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
s = open(p).read()
s_new, n = re.subn(r"(device->buffer_device_address\s*=\s*)[^;]+;", r"\1false;", s)
assert n > 0, "Assignment not found"
open(p, "w").write(s_new)
print(f"Disabled buffer_device_address in {n} place(s)")
'

cmake -B build -G Ninja \
  -DGGML_RPC=ON \
  -DGGML_VULKAN=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DVulkan_INCLUDE_DIR=$PREFIX/include/c++/v1 \
  -DVulkan_GLSLC_EXECUTABLE=$HOME/shaderc/build/glslc/glslc

cmake --build build --config Release --target ggml-rpc-server -j$(nproc)
```

### 5. Start the RPC Worker on the Phone
Start the worker **before** launching or restarting the TrueNAS container:
```bash
termux-wake-lock
cd ~/llama.cpp

# For Qualcomm Adreno GPUs (uses Mesa Turnip driver):
VK_ICD_FILENAMES=$PREFIX/share/vulkan/icd.d/freedreno_icd.aarch64.json ./build/bin/ggml-rpc-server -H 0.0.0.0 -p 50052 -d Vulkan0

# For non-Adreno GPUs (Mali / Xclipse using stock Android Vulkan) run the following command:
# GGML_VK_DISABLE_COOPMAT=1 ./build/bin/ggml-rpc-server -H 0.0.0.0 -p 50052 -d Vulkan0
```
Verify that `Devices:` lists `Vulkan0` and the server is listening on `0.0.0.0:50052`.

---

## Part 3: Deploy the TrueNAS Custom App

1. In TrueNAS, go to **Apps** -> **Discover Apps** -> **Custom App** (or edit your existing `phone-llama` app).
2. Configure the fields as follows:
   * **Application Name:** `phone-llama`
   * **Image Repository:** `llama-rpc-cuda`
   * **Image Tag:** `latest`
   * **Pull Policy:** `Pull the image if it is not already present on the host.`
3. Under **Container Configuration -> Command**, click **Add** for **each individual token** (do **not** combine a flag and its value in the same box, or `llama-server` will fail with `invalid argument`):
   * Box 1: `-m`
   * Box 2: `/models/Qwen3-30B-A3B-Q4_K_M.gguf` *(or `/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf` for testing)*
   * Box 3: `--host`
   * Box 4: `0.0.0.0`
   * Box 5: `--port`
   * Box 6: `8080`
   * Box 7: `--rpc`
   * Box 8: `192.168.1.240:50052,192.168.1.241:50052` *(comma-separated list of all active phone IPs and ports)*
   * Box 9: `--split-mode`
   * Box 10: `layer`
   * Box 11: `--no-warmup`
   * Box 12: `-ngl`
   * Box 13: `99`
   * Box 14: `-c`
   * Box 15: `4096`
   *(Optional: When testing a small model like `Llama-3.2-1B` that fits entirely on the RTX 3070, add two extra boxes `--tensor-split` and `1,1` to force layers onto the phone. Remove `--tensor-split` for large models so `llama-server` splits layers automatically based on free memory.)*
4. **Network Configuration -> Ports:**
   * **Port Bind Mode:** `Publish port on the host for external access`
   * **Host Port:** `8024`
   * **Container Port:** `8080`
   * **Protocol:** `TCP`
5. **Storage Configuration:**
   * **Type:** `Host Path (Path that already exists on the system)`
   * **Mount Path:** `/models`
   * **Host Path:** `/mnt/app_pool/phone-llama/models`
6. **Resources Configuration:**
   * Check **NVIDIA GeForce RTX 3070** -> **Use this GPU**.
7. Click **Save** to start the container.

---

## Part 4: Verify and Configure the Web UI

1. **Confirm Cluster Handshake:**
   * On each phone, Termux will log ~13 rapid `Accepted client connection` / `Client connection closed` capability probes followed by a persistent `Accepted client connection`.
   * In TrueNAS **Apps -> Installed -> phone-llama -> Logs**, verify that `CUDA0` (RTX 3070) and every `RPC` phone device appear with assigned layer buffers, ending with `server is listening on http://0.0.0.0:8080`.
2. **Disable Web UI Tools for Small Test Models:**
   * Open `http://TRUENAS_IP:8024` in a browser, click the **Settings (gear icon)**, and disable built-in **Tools / MCP** if testing smaller models like `Llama-3.2-1B` so background tool-call turns do not trigger `Stream resume produced no new bytes` errors.

---

## Quick Troubleshooting

* **`Failed to create server socket` on the phone:** A previous `ggml-rpc-server` process is still holding the port or Android has the socket in `TIME_WAIT`. Kill lingering processes with `pkill -9 -f ggml-rpc-server` or increment the port (e.g., `-p 50053`) and update the matching IP:port in TrueNAS `--rpc`.
* **Container fails immediately on startup:** Every IP listed in `--rpc` must already have `ggml-rpc-server` running before the container boots; remove any offline phone IPs from the `--rpc` argument.

---

## How Everything Comes Together:
This is a breakdown of how all of the `Tools & Concepts` interact with eachother to go from prompt to output.

### Build Time
`glslc` (which is apart of `shaderc`) compiles the shader source code (cloned from `llama.cpp`) into portable SPIR-V binary instructions, using `SPIRV-Headers` definitions so the generated bytecode matches the SPIR-V specification.

### Builds are Ran on Devices
Once `ggml-rpc-server` and `llama-server` are compiled from the same `llama.cpp` commit, `llama-server` is ran in a Docker container on the coordination server to first receive prompts to the LLM via the Web UI/API. `ggml-rpc-server` (built from `llama.cpp` with `ggml-vulkan` using `glslc` and `SPIRV-Headers`) runs on each worker phone to accept remote compute requests over the network.

### Prompting
The user types a prompt into the `llama-server` Web UI, then `llama-server` turns the prompt into tokens and builds the compute graph for the model. It then assigns layers/tensors to both itself and each distributed phone RPC worker.

### Devices Receive Work
Inside Termux (using Termux paths rooted at `$PREFIX`), `ggml-rpc-server` receives the weights, tensors, and compute instructions from `llama-server` over the network. `ggml-vulkan` takes those neural network operations and maps them to Vulkan compute buffers and compute shaders.

Vulkan is the GPU compute API and `mesa-vulkan-icd-freedreno` is the Vulkan Driver for the phones' GPUs that translates Vulkan commands and SPIR-V shaders into native GPU instructions. The shaders run on thousands of GPU threads in parallel to do the math for the assigned layers and return the result back to the coordination server. During this time the coordination server is also doing the math for its own assigned layers.


### Response
The coordination server takes the results from each distributed phone and itself, predicts the next token, and repeats this process until finished. This is when the output is finally displayed to the user. 