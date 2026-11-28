# syntax=docker/dockerfile:1
# =======================================
# Base image: ROS Noetic (Ubuntu 20.04)
# =======================================
#FROM ros:noetic-ros-core
ARG ROS_PLATFORM=linux/amd64
FROM --platform=${ROS_PLATFORM} ros:noetic-ros-core
ARG ROS_PLATFORM
#FROM --platform=linux/amd64 ros:noetic-desktop-full

# Match the frozen ROS Noetic repository with an immutable Ubuntu snapshot.
# Plain-HTTP requests to the base image's archive mirrors can be silently
# dropped, leaving apt with only the ROS index and causing misleading "not
# installable" errors for Ubuntu packages such as Qt, Ogre, Assimp, and Gazebo.
ARG UBUNTU_SNAPSHOT=20250609T000000Z
# Keep downloaded debs in the BuildKit cache across apt invocations.
RUN sed -i \
    -e "s|http://archive.ubuntu.com/ubuntu/|https://snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/|g" \
    -e "s|http://security.ubuntu.com/ubuntu/|https://snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/|g" \
    /etc/apt/sources.list \
    && rm -f /etc/apt/apt.conf.d/docker-clean

# Retry transient 5xx responses from snapshot.ubuntu.com during both index and
# archive downloads.
# Install basic tools and Python packages
RUN --mount=type=cache,id=focal-apt-lists-${ROS_PLATFORM},target=/var/lib/apt/lists,sharing=locked \
    --mount=type=cache,id=focal-apt-archives-${ROS_PLATFORM},target=/var/cache/apt/archives,sharing=locked \
    apt-get -o Acquire::Retries=10 -o Acquire::https::Timeout=120 update \
    && apt-get -o Acquire::Retries=10 -o Acquire::https::Timeout=120 install -y \
    python3-pip \
    python3-catkin-tools \
    python3-rosdep \
    git \
    ros-noetic-rospy \
    ros-noetic-tf2 \
    ros-noetic-tf2-ros

RUN --mount=type=cache,id=focal-apt-lists-${ROS_PLATFORM},target=/var/lib/apt/lists,sharing=locked \
    --mount=type=cache,id=focal-apt-archives-${ROS_PLATFORM},target=/var/cache/apt/archives,sharing=locked \
    apt-get -o Acquire::Retries=10 -o Acquire::https::Timeout=120 update \
    && apt-get -o Acquire::Retries=10 -o Acquire::https::Timeout=120 install -y \
    ros-noetic-geometry-msgs \
    ros-noetic-sensor-msgs \
    ros-noetic-std-msgs \
    ros-noetic-visualization-msgs \
    ros-noetic-rviz \
    ros-noetic-gazebo-ros \
    ros-noetic-gazebo-ros-pkgs


# Initialize rosdep (Added fix for potential double-init)
RUN if [ ! -d /etc/ros/rosdep/sources.list.d/ ]; then rosdep init; fi && rosdep update

# =======================================
# Set up catkin workspace
# =======================================
ENV CATKIN_WS=/root/catkin_ws
RUN mkdir -p $CATKIN_WS/src
WORKDIR $CATKIN_WS/src

# Initialize workspace properly
RUN /bin/bash -c "source /opt/ros/noetic/setup.bash && catkin_init_workspace"

# =======================================
# Install Dependencies (CRITICAL STEP)
# =======================================
# Install ROS dependencies from the manifest without invalidating this layer
# when application source changes.
RUN mkdir -p ./astrobee_grasp
COPY ./astrobee_grasp/package.xml ./astrobee_grasp/package.xml
WORKDIR $CATKIN_WS
RUN --mount=type=cache,id=focal-apt-lists-${ROS_PLATFORM},target=/var/lib/apt/lists,sharing=locked \
    --mount=type=cache,id=focal-apt-archives-${ROS_PLATFORM},target=/var/cache/apt/archives,sharing=locked \
    apt-get -o Acquire::Retries=10 -o Acquire::https::Timeout=120 update \
    && rosdep install --from-paths src --ignore-src -r -y
#
## Install desktop + VNC
#RUN apt-get update && apt-get install -y \
#    xfce4 \
#    xfce4-goodies \
#    tightvncserver \
#    dbus-x11 \
#    xterm \
#    ros-noetic-rviz \
#    ros-noetic-gazebo-ros-pkgs \
#    ros-noetic-gazebo-ros-control \
#    && rm -rf /var/lib/apt/lists/*

## Create VNC startup script
#RUN mkdir -p /root/.vnc
#
#RUN echo '#!/bin/bash\n\
#xrdb $HOME/.Xresources\n\
#startxfce4 &' > /root/.vnc/xstartup
#
#RUN chmod +x /root/.vnc/xstartup

## Expose VNC port
#EXPOSE 5901

# Install Python dependencies
COPY ./requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip pip3 install -r /tmp/requirements.txt

# Copy application source after dependency installation for fast code rebuilds.
WORKDIR $CATKIN_WS/src
COPY ./astrobee_grasp ./astrobee_grasp

# =======================================
# Build the catkin workspace
# =======================================
# Only build ONCE after all dependencies are present
WORKDIR $CATKIN_WS
RUN /bin/bash -c "source /opt/ros/noetic/setup.bash && catkin_make"

# Source ROS & catkin automatically for interactive shells
RUN echo "source /opt/ros/noetic/setup.bash" >> /root/.bashrc
RUN echo "source $CATKIN_WS/devel/setup.bash" >> /root/.bashrc

WORKDIR $CATKIN_WS
CMD ["roslaunch", "astrobee_grasp", "gazebo_perception.launch"]
