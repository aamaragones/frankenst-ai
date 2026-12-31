"""Format species data for both Responses examples."""


def evolution_answer(
    name: str, found: bool, evolutions: list[str], language: str
) -> str:
    spanish = language == "es"
    if not found:
        return "Especie desconocida." if spanish else "Unknown species."
    if not evolutions:
        return f"{name} no evoluciona." if spanish else f"{name} has no next evolution."
    verb = "evoluciona a" if spanish else "evolves into"
    return f"{name} {verb} {', '.join(evolutions)}."
