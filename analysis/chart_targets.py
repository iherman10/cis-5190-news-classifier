from pathlib import Path

import matplotlib.pyplot as plt
import portfolio_charts as pc

#________
PAPER_FIG_DIR = Path("paper/figures")


#________
def save_chart(draw, path, paper=False, formats=("png",)):
    path = Path(path)
    if paper:
        pc.apply(background="white")
        fig = draw()
        pc.save(fig, PAPER_FIG_DIR / path.name, formats=formats)
        plt.close(fig)

    pc.apply()
    fig = draw()
    pc.save(fig, path, formats=formats)
    plt.show()
