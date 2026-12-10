"""Where the study data are. One place to change it for another computer.

Order: 1) environment variable GAIT_BASE, 2) the first line of data_folder.txt next to the scripts,
3) the original folder D:\\Studies\\12_Nov_2026.
The data folder must hold Qualisys\\, Shimmer_Sensor_Data\\ and Videos\\ as in the original study."""
import os

DEFAULT = r'D:\Studies\12_Nov_2026'


def base():
    b = os.environ.get('GAIT_BASE')
    if b:
        return b
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_folder.txt')
    if os.path.isfile(f):
        with open(f, encoding='utf-8-sig') as fh:
            for line in fh:
                line = line.strip().strip('"')
                if line and not line.startswith('#'):
                    return line
    return DEFAULT
