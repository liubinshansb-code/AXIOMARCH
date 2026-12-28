def phi(h, g, c):
    return [len(h), c, len(set(h) - set(g)), len(set(h)), len(set(g) - set(h)), len(h) - len(g), len(set(h) & set(g)), int(len(h) < len(g)), int(h[1:3] == g[1:3]), len(h) - len(set(h)), *[h.count(x) for x in ('->', '<->', '-.', '/\\', '\\/', 'e.', '=', 'A.', 'E.')]]
