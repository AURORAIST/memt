"""Exact unions of logical rectangular regions, including sparse point writes."""


def covers(regions, target):
    if target in regions:
        return True
    parts = [
        part for region in regions if (part := region.intersection(target)) is not None
    ]
    for row in range(target.row_start, target.row_stop):
        intervals = sorted(
            (p.column_start, p.column_stop)
            for p in parts
            if p.row_start <= row < p.row_stop
        )
        end = target.column_start
        for start, stop in intervals:
            if start > end:
                return False
            end = max(end, stop)
        if end < target.column_stop:
            return False
    return True
