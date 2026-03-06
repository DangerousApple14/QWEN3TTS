import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    device_map="cuda:0",
    dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
)

"""ref_audio = []
for i in range(1, 22):
    if i < 10:
        ref_audio.append(f"out00{i}.wav")
    else:
        ref_audio.append(f"out0{i}.wav")
"""

# ref_text  = "はーい、おはよう。あなたに会えて嬉しいわ。甘いスイーツは甘い女の子に似合うと思わない？私もそう思うわ。私がうるさい？だってあなたに言いたいことがたくさんあるの。あのふわふわした雲、私に似てると思わない？よく他の子と艦長の話をするわ。内容、知りたいの？聞きだいことがたくさんあるようね。焦らないで、時間はあるわ。私の名前を間違えないように。でないと怒るからね。艦長は想像よりずっと可愛らしい。ふふっ、私の想像が気になるの？落ち葉や新雪を踏む感覚は好き？私は好きよ。あの白い髪の女の子が芽衣の。ふふっ、見ーつけた。動かないで、ちょっとこっちを見て。よし、私は綺麗に映ってる？これはエデンが作った服なんだけど、好き？それとも私が？ピンクの髪の可愛い女の子といえば誰でしょう？3, 2, 1, 答えて！今日は私の誕生日よ。一緒にお祝いしてくれる？二人だけで。日が暮れたわ。これからは、いたずらする時間よ。昼の私と、夜の私。どっちの方が好き？気にしないで。綺麗な少女には秘密がある。そうでしょ？女の子と一緒にいる時は、相手の目をちゃんと見ないとね。あれはフカ？へえ、新しい友達ができたの？よかった。私みたいに綺麗な子がいっぱい！ここは天国？時間があったら相手して。可愛い私を放っておけないでしょ？今日の任務は全部クリア。さすがね、褒めてあげる。"
ref_text = "Trains are such marvelous machines of transportation! How romantic they are!"

prompt_items = model.create_voice_clone_prompt(
    ref_audio="niceTrain.wav",
    ref_text=ref_text,
    x_vector_only_mode=False
)

script = ["Broski! You are doing great! Keep it up!"]

wavs, sr = model.generate_voice_clone(
    text=script,
    language=["English" for _ in range(len(script))],
    voice_clone_prompt=prompt_items,
)

for i in range(len(script)):
    sf.write(f"output_voice_clone_{i+1}.wav", wavs[i], sr)
