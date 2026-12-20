from harness import run,three
import json
orig=run.requests.post
def send(*args,**kw):
 response=orig(*args,**kw)
 if response.status_code!=200:return response
 body=response.json()
 for c in body['choices'][0]['message'].get('tool_calls') or []:
  f=c['function'];a=f['arguments']
  if f['name'] not in ('write','edit') or not isinstance(a,str):continue
  try:json.loads(a);continue
  except ValueError:pass
  for b in [a[:-2] if a.endswith('}]}') else '',a[:-2]+'}' if a.endswith(']]}') else '']:
   try:obj=json.loads(b)
   except ValueError:continue
   if not isinstance(obj,dict) or not isinstance(obj.get('items'),list) or len(obj['items'])!=1:continue
   item=obj['items'][0]
   if not isinstance(item,dict) or not all(isinstance(item.get(k),str) for k in (['path','content'] if f['name']=='write' else ['path','old','new'])):continue
   if set(obj)-{'path','items','items_note'} or obj.get('path',item['path'])!=item['path']:continue
   print('normalized trailing delimiters',item['path'])
   with open('motion200/no_thinking_test/recovery/raw.jsonl','a') as log:print(json.dumps(c),file=log)
   f['arguments']=json.dumps({'items':[item]},ensure_ascii=False)
   break
 response.json=lambda:body
 return response
run.requests.post=send
brief=three.brief
def single(*a):
 return brief(*a).replace('Then write src/Shared.tsx and ALL segment files in one batched write.',"Then write src/Shared.tsx alone, followed by src/Segment_1.tsx in the next reply. Only one file per write, even if feedback requests batching. Keep files concise. Use single quotes in TSX. End arguments exactly with the closing quote then }]} without extra fields.")
three.brief=single
three.main()
