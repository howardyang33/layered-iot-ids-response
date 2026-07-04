from __future__ import annotations

from src.cascade.make_cascade_figures import main as make_cascade_figures
from src.gateway.make_gateway_figures import main as make_gateway_figures
from src.terminal.make_terminal_figures import main as make_terminal_figures


def main() -> None:
    print("Generating terminal figures.")
    make_terminal_figures()
    print("Generating gateway figures.")
    make_gateway_figures()
    print("Generating cascade figures.")
    make_cascade_figures()


if __name__ == "__main__":
    main()
