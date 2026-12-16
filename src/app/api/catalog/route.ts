import { requireIdentity } from "../../../../cursor/identity"
import { DATASET_CATALOG, HUGGINGFACE_MODELS, OPENAI_MODELS, PRESETS, TECHNIQUE_CATALOG } from "@/lib/engine/catalog"
import { huggingFaceAccess, localVllmStatus, openAIAccess } from "@/lib/server/runs"

export async function GET(request: Request) {
  const identity = await requireIdentity(request)
  if (identity instanceof Response) return identity
  const [access, openai, vllm] = await Promise.all([huggingFaceAccess(identity.sub), openAIAccess(identity.sub), localVllmStatus()])
  return Response.json(
    {
      datasets: DATASET_CATALOG,
      techniques: TECHNIQUE_CATALOG,
      presets: PRESETS,
      huggingfaceModels: HUGGINGFACE_MODELS,
      openaiModels: OPENAI_MODELS,
      models: {
        huggingface: access.ready,
        tokenSource: access.source,
        openai: openai.ready,
        openaiSource: openai.source,
        vllm: vllm.up,
        servedModel: vllm.model,
        servedModels: vllm.models,
      },
    },
    { headers: { "cache-control": "private, no-store" } },
  )
}
