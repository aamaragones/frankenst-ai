import azure.functions as func

from core_ai_examples.services.functions.get_evolution_mcptool.function import bp_1
from core_ai_examples.services.functions.indexer_pokeseriex_eventgrid.function import (
    bp_2,
)
from core_ai_examples.services.functions.retriever_pokeseriex_mcptool.function import (
    bp_3,
)

app = func.FunctionApp()

# Register all the Blueprint apps
bps = [
    bp_1,
    bp_2,
    bp_3,
]
for bp in bps:
    app.register_functions(bp)
