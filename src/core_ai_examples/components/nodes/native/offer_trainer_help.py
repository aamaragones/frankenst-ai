from core_ai_examples.schemas.stategraph.oak_router import TrainerRequest


def offer_trainer_help(state: TrainerRequest) -> dict[str, str]:
    return {"guidance": f"Ask about either evolutions or moves for {state['query']}."}
