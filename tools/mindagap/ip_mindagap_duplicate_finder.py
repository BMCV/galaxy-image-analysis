#!/usr/bin/env python
# Written for the Biomedical Computer Vision Group (BMCV), Heidelberg University.
#
# Forwards to the duplicate finder of the mindagap package, which marks
# duplicated spots in a spot table of a tiled image.
#
# Usage: ip_mindagap_duplicate_finder.py INPUT X_TILESIZE [Y_TILESIZE]
#        [WINDOWSIZE MAXFREQ MIN_MODE]

import shutil
import subprocess
import sys


def main():
    executable = shutil.which('duplicate_finder.py')
    if executable is None:
        sys.exit("The mindagap entry point 'duplicate_finder.py' was not found on the PATH")
    result = subprocess.run([sys.executable, executable] + sys.argv[1:])
    sys.exit(result.returncode)


if __name__ == '__main__':
    main()
