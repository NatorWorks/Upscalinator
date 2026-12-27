import multiprocessing
import os
import sys


def main():
    if "--version" in sys.argv:
        from upscalinator import __version__
        print("Upscalinator", __version__)
        return 0
    from upscalinator.gui import run
    app, w = run(sys.argv)
    r = app.exec()
    sys.stdout.flush()
    os._exit(r)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
