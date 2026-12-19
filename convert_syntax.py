"""Convert pre-2.33 Stan array declarations to the current syntax.
Only declarations of the form `TYPE name[dims];` are rewritten as `array[dims] TYPE name;`.
No other character of the model is changed."""
import re,sys,glob,os
pat=re.compile(r'^(\s*)((?:int|real)(?:<[^>]*>)?|vector(?:<[^>]*>)?\[[^\]]+\])\s+(\w+)\[([^\]]+)\]\s*;',re.M)
os.makedirs('models_conv',exist_ok=True)
for f in glob.glob('models/*.stan'):
    s=open(f).read()
    t,n=pat.subn(lambda m:f"{m.group(1)}array[{m.group(4)}] {m.group(2)} {m.group(3)};",s)
    open('models_conv/'+os.path.basename(f),'w').write(t)
    print(os.path.basename(f),'declarations converted:',n)
