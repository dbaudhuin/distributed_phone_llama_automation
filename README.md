TODO:
- Make Ansible for RPC Phone workers.
- Go from instructions people use to make a Docker Image, to giving them an already made image and instructions on how to modify the current docker image. Provide the proper MIT License and credit the authors of llama.cpp.
- Flesh out where customizations per end user need to be.
- Polish README (Specify only testing has been on Moto G Stylus 2024 and Moto G Play 2026).
- Add "In English" blurbs so its apparent where I ran into issues and AI fixed it with random changes.

Things for end users to update (Denoted with Brackers {}):
custom_CUDA_llama_docker_container.yml:
services
    command: >
        -m /models/{Desired Model}
        --rpc {Phone IP Address:50052}, {Phone IP Address:50052}, ...


## License

The Ansible playbooks, Docker Compose configurations, and documentation in this repository are licensed under the [MIT License](LICENSE).

The prebuilt container image and instructions on generating a custom container image (detailed in [custom_CUDA_llama_docker_container.yml](custom_CUDA_llama_docker_container.yml)) are derived from [`ghcr.io/ggml-org/llama.cpp:server`](https://github.com/ggml-org/llama.cpp) (MIT License). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for upstream copyright and license notices. External tools installed during setup (such as `shaderc` and Termux) and third-party AI models remain subject to their respective upstream licenses.