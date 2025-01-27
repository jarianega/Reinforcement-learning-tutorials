pip install gym pyvirtualdisplay
apt-get update
apt-get install -y xvfb python-opengl ffmpeg
apt-get install -y cmake
pip install --upgrade setuptools
pip install ez_setup
pip install gym[atari]
pip install -r requirements.txt
python -m atari_py.import_roms Pong/ROMs