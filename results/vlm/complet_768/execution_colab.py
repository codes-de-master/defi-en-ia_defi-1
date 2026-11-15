# Deuxième passe : même modèle, mêmes images et même prompt, budget porté à 768 tokens
# Les résultats initiaux à 256 tokens restent conservés séparément.
import gc, json, time, shutil
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from datetime import datetime, timezone
COMPLETE_OUTPUT = PROJECT / 'runs/vlm-colab-20261115-complet'
COMPLETE_OUTPUT.mkdir(parents=True, exist_ok=True)
MODEL_ID = 'Qwen/Qwen3-VL-4B-Instruct'
MAX_NEW_TOKENS = 768
gc.collect()
torch.cuda.empty_cache()
load_start = time.perf_counter()
qwen_model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.float16, device_map='auto').eval()
qwen_processor = AutoProcessor.from_pretrained(MODEL_ID)
shared_load_seconds = time.perf_counter() - load_start
runtime = {'started_utc': datetime.now(timezone.utc).isoformat(), 'gpu': torch.cuda.get_device_name(0), 'packages': {p: version(p) for p in ['torch','transformers','qwen-vl-utils','accelerate']}, 'model_loading_shared': True, 'shared_load_seconds': shared_load_seconds, 'max_new_tokens': MAX_NEW_TOKENS, 'reason': 'Les trois descriptions initiales étaient coupées à la limite de 256 tokens.'}
(COMPLETE_OUTPUT / 'runtime.json').write_text(json.dumps(runtime, indent=2))
shutil.copy2(VLM_OUTPUT / 'source_excerpts.json', COMPLETE_OUTPUT / 'source_excerpts.json')
complete_results = []
for index, initial in enumerate(initial_results):
    stem = Path(initial['source']).stem
    original_output = VLM_OUTPUT / stem
    actual_clip = original_output / 'clip.mp4'
    prepared = media.prepare_vlm_video(actual_clip)
    text = qwen_processor.apply_chat_template(prepared['messages'], tokenize=False, add_generation_prompt=True)
    inputs = qwen_processor(text=text, images=prepared['images'], videos=prepared['videos'], video_metadata=prepared['metadata'], return_tensors='pt', do_resize=False, **prepared['kwargs']).to(qwen_model.device)
    print('Génération complète :', stem, flush=True)
    torch.cuda.synchronize()
    tick = time.perf_counter()
    with torch.inference_mode():
        generated = qwen_model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    torch.cuda.synchronize()
    generation_seconds = time.perf_counter() - tick
    output_ids = generated[0, inputs.input_ids.shape[1]:]
    answer = qwen_processor.decode(output_ids, skip_special_tokens=True)
    eos_ids = qwen_model.generation_config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else (eos_ids or [])
    result = dict(initial, description=answer, generation_seconds=generation_seconds, load_seconds=shared_load_seconds if index == 0 else 0.0, model_loading_shared=True, max_new_tokens=MAX_NEW_TOKENS, generated_tokens=int(output_ids.numel()), hit_token_limit=int(output_ids.numel()) >= MAX_NEW_TOKENS, ended_by_eos=int(output_ids[-1]) in eos_ids, sampling=prepared['sampling'], revision=getattr(qwen_model.config, '_commit_hash', None))
    target = COMPLETE_OUTPUT / stem
    target.mkdir(exist_ok=True)
    (target / 'description.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
    (target / 'description.txt').write_text(answer)
    shutil.copy2(original_output / 'evaluation_manuelle.csv', target / 'evaluation_manuelle.csv')
    complete_results.append(result)
    print(answer, flush=True)
    print('Tokens :', result['generated_tokens'], '| EOS :', result['ended_by_eos'], '| secondes :', round(generation_seconds, 2), flush=True)
    del inputs, generated, output_ids, prepared
    gc.collect()
    torch.cuda.empty_cache()
(COMPLETE_OUTPUT / 'results.json').write_text(json.dumps(complete_results, indent=2, ensure_ascii=False))
del qwen_model, qwen_processor
gc.collect()
torch.cuda.empty_cache()
print('TERMINÉ : trois descriptions complètes sauvegardées sur Drive.', flush=True)
