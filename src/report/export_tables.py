from __future__ import annotations

from src.cascade.make_cascade_figures import main as make_cascade_outputs
from src.gateway.make_gateway_figures import main as make_gateway_outputs
from src.terminal.make_terminal_figures import main as make_terminal_outputs


def main() -> None:
    print("Exporting terminal representative tables.")
    make_terminal_outputs()
    print("Exporting gateway representative tables.")
    make_gateway_outputs()
    print("Exporting cascade representative tables.")
    make_cascade_outputs()


if __name__ == "__main__":
    main()
