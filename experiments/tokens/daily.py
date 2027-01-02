import data, core

core.Query.channels = 6
core.LENGTH = {n: (n, 1) for n in (14, 30, 90)}
core.check()
data.run(core.train, [17, 29, 43], [24])
