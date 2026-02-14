#!/bin/bash
# A deployment script that builds and downloads all the necessary things

# config, vast-related are used only in deploy
VAST_EXE="$HOME/vast"
VAST_SSH_KEY="$HOME/.ssh/vast"
BASE_MODEL_URL="https://huggingface.co/steampunque/gemma-3-27b-it-Hybrid-GGUF/resolve/main/gemma-3-27b-it.Q4_K_H.gguf"
MMPROJ_URL="https://huggingface.co/steampunque/ultravox-v0_6-gemma-3-27b-Hybrid-GGUF/resolve/main/ultravox-v0_6-gemma-3-27b.mmproj.gguf"
RVC_MODEL_INDEX="./models/TITAN_RVC.index"
RVC_MODEL_PTH="./models/TITAN_RVC_50e_900s.pth"

if [[ "$1" != "deploy" ]]; then
    read -p "vast instance id: " VAST_INSTANCE_ID

    ssh_url=$($VAST_EXE ssh-url $VAST_INSTANCE_ID)
    user_and_ip=$(echo $ssh_url | sed "s/ssh:\/\///g" | sed -n 's/\(^.*@[0-9.]*\).*$/\1/p')
    port=$(echo $ssh_url | sed "s/ssh:\/\///g" | sed -E 's/.*:([0-9]+)(\/.*)?/\1/')

    echo "SSH Url: $ssh_url"
    echo "Current script location: $0"

    echo "Uploading this script..."
    rsync -p $port -r -v --progress -e "ssh -p $port -i $VAST_SSH_KEY -o StrictHostKeychecking=no" $0 $user_and_ip:/workspace/deploy.sh

    echo "Uploading runtime scripts..."
    zip /tmp/deployment_insane_idea.zip .gitignore server.py pyproject.toml run_model.sh config-server.toml
    rsync -p $port -r -v --progress -e "ssh -p $port -i $VAST_SSH_KEY -o StrictHostKeychecking=no" /tmp/deployment_insane_idea.zip $user_and_ip:/workspace/deployment_insane_idea.zip

    echo "Uploading models... (this will take some time)"
    zip -j /tmp/deployment_insane_idea_models.zip $RVC_MODEL_INDEX $RVC_MODEL_PTH
    rsync -p $port -r -v --progress -e "ssh -p $port -i $VAST_SSH_KEY -o StrictHostKeychecking=no" /tmp/deployment_insane_idea_models.zip $user_and_ip:/workspace/deployment_insane_idea_models.zip

    echo "Cleaning up temporary files..."
    rm /tmp/deployment_insane_idea*

    echo "Now running the deploy.sh script on the remote server"
    ssh -i ~/.ssh/vast $ssh_url -o StrictHostKeychecking=no 'chmod +x /workspace/deploy.sh && /workspace/deploy.sh deploy'

    echo "Remote script completed. Run $ssh_url to connect to the server"
    echo $ssh_url
else
    set -eo pipefail
    # Use the vastai/base-image_cuda image; some tools used here are assumed to exist
    cd /workspace

    # dependency
    apt-get install -y python3-pyaudio

    # build llama
    if [[ ! -d "llama.cpp" ]]; then
        git clone --depth=1 https://github.com/ggml-org/llama.cpp.git /workspace/llama.cpp
        pushd llama.cpp
        cmake -B build -DGGML_CUDA=ON
        cmake --build build --config Release -j$(nproc)
        popd
        echo "export PATH=\$PATH:/workspace/llama.cpp/build/bin" >> $HOME/.bashrc
    fi

    rm -rf insane-idea
    mkdir -p insane-idea
    pushd insane-idea
    mkdir -p models
    echo "Unzipping models..."
    unzip /workspace/deployment_insane_idea_models.zip -d models/
    echo "Unzipping scripts..."
    unzip /workspace/deployment_insane_idea.zip
    chmod +x run_model.sh
    uv sync

    # get models
    wget $BASE_MODEL_URL
    wget $MMPROJ_URL
    popd

    # cleanup
    echo "Peforming cleanup..."
    rm /workspace/deployment_insane_idea*

    echo "Deployed."
fi
