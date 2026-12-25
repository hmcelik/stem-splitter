import multiprocessing
import sys


def run():
    # "--cli" gives the packaged app the command line of stemsplitter.engine.
    if sys.argv[1:2] == ["--cli"]:
        from stemsplitter.engine import main
        return main(sys.argv[2:])
    from stemsplitter.gui import main
    return main()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(run())
