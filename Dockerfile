ARG PYTORCH="2.2.1"
ARG CUDA="12.1"
ARG CUDNN="8"

FROM pytorch/pytorch:${PYTORCH}-cuda${CUDA}-cudnn${CUDNN}-devel

# Ensure CUDA toolkit is available
ENV CUDA_HOME /usr/local/cuda
ENV LD_LIBRARY_PATH /usr/local/cuda/lib64:$LD_LIBRARY_PATH
ENV PATH /usr/local/cuda/bin:$PATH

# Verify CUDA toolkit
RUN nvcc --version

RUN export TORCH_CUDA_ARCH_LIST="6.0 6.1 7.0 8.0+PTX" \
	&& export TORCH_NVCC_FLAGS="-Xfatbin -compress-all" \
	&& export CMAKE_PREFIX_PATH="$(dirname $(which conda))/../" 

# INIT OF FIX FOR GPG KEY -- Hopefully they will fix this soon
RUN apt-key adv --fetch-keys https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/3bf863cc.pub
# END OF FIX FOR GPG KEY

# Update the system and install required packages
RUN apt-get update 

# apt and apt-get installations
RUN apt install -y vim git unzip \
        && apt-get install -y libosmesa6-dev build-essential libgl1-mesa-dev libglu1-mesa-dev freeglut3-dev libopenmpi-dev tmux wget libglib2.0-0


ENV TORCH_CUDA_ARCH_LIST "6.0;6.1;7.0;7.5;8.0;8.6+PTX"
ENV TORCH_NVCC_FLAGS "-Xfatbin -compress-all"
ENV CUDA_HOME /usr/local/cuda

ENV CONDA_DIR /opt/conda
ENV PATH $CONDA_DIR/bin:$PATH

ENV PROJECT_PATH=/project
WORKDIR $PROJECT_PATH

RUN echo "Installing basic conda environment for PyTorch..." \
        && conda create --name main python=3.12 -y \
        && . /opt/conda/etc/profile.d/conda.sh \
        && conda activate main \
        && pip install git+https://github.com/openai/CLIP.git@a1d0717 \
        && pip install ffmpeg-python==0.2 \
        && pip install nncore==0.4.2 \
        && pip install scikit-learn==1.4.1.post1 \
        && pip install torch==2.2.1 \
        && pip install torchvision==0.17.1 \
        && pip install wandb \
        && pip install einops
RUN echo ". /opt/conda/etc/profile.d/conda.sh  && conda activate main" > ~/.bashrc
