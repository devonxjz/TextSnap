from unicodedata import normalize


def scoring_text(text: str) -> str:
    return " ".join(normalize("NFC", text).split())


def edit_distance(reference: str, predicted: str) -> int:
    previous = list(range(len(predicted) + 1))
    for row, expected in enumerate(reference, 1):
        current = [row]
        for column, actual in enumerate(predicted, 1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (expected != actual),
            ))
        previous = current
    return previous[-1]
