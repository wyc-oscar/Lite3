"""只在第一次发现仪表前搜索。每次小角度转动后必须重新取图。"""


# 复用对准程序的短转动作，先向左，再扫向右，最后尝试回到初始朝向。
SWEEP = ("search_left",) * 4 + ("search_right",) * 8 + ("search_left",) * 4


class GaugeSearch:
    def __init__(self):
        self.steps = 0
        self.found = False

    def observe(self, direction):
        if direction != "lost":
            self.found = True
            return direction
        if self.found:
            return "wait"
        if self.steps == len(SWEEP):
            return "exhausted"
        return SWEEP[self.steps]
