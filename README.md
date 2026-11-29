TODO:
- Make Ansible for RPC Phone workers.
- Go from instructions people use to make a Docker Image, to giving them an already made image and instructions on how to modify the current docker image.
- Flesh out where customizations per end user need to be.
- Polish README (Specify only testing has been on Moto G Stylus 2024 and Moto G Play 2026).

Things for end users to update (Denoted with Brackers {}):
custom_CUDA_llama_docker_container.yml:
services
    command: >
        -m /models/{Desired Model}
        --rpc {Phone IP Address:50052}, {Phone IP Address:50052}, ...
