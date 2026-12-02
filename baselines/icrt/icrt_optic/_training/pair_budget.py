"""The exact optimizer budget over complete pairs, and the resume cursor of that schedule."""


def limit_groups(groups, budget):
    if budget is None:
        return groups
    if type(budget) is not int or budget <= 0 or budget > sum(map(len, groups)):
        raise ValueError("Optimizer budget outside available schedule")
    limited = []
    remaining = budget
    for group in groups:
        if remaining == 0:
            break
        limited.append(group[:remaining])
        remaining -= len(limited[-1])
    return limited


def validate_cursor(progress, groups):
    epoch, cursor, update = (progress[k] for k in ("pass_index", "next_update_in_pass", "optimizer_updates"))
    if not 0 <= epoch <= len(groups):
        raise ValueError("Pass cursor outside frozen schedule")
    if epoch == len(groups):
        valid = cursor == 0
    else:
        valid = 0 <= cursor < len(groups[epoch])
    if not valid or update != sum(map(len, groups[:epoch])) + cursor:
        raise ValueError("Optimizer update does not match saved partial-pass cursor")
