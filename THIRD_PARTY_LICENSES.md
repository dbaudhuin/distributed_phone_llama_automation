## llama.cpp License:
### Source: https://github.com/ggml-org/llama.cpp/blob/master/LICENSE
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### Notes:
- The prebuilt container image provided in "README.md" and the instructions on generating a custom container image (detailed in [custom_CUDA_llama_docker_container.yml](custom_CUDA_llama_docker_container.yml)) are derived from the ghcr.io/ggml-org/llama.cpp:server image.

- Shaderc (Apache 2.0 License) and Termux (GPLv3 License) are installed externally by the user rather than bundled in this repository.

- No 3rd Party AI models are included in this repository. Any 3rd Party AI models downloaded by the user remain subject to their respective upstream licenses.