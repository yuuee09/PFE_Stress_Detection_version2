from flask import Flask, render_template, request
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
import torch
import numpy as np
import os
from pydub import AudioSegment

app = Flask(__name__)

model_path = r"C:\Users\X1\Downloads\PFE_Stress_Detection-main\models"

print("=" * 60)
print("Loading Native Wav2Vec2 Multi-Class Pipeline...")
feature_extractor = AutoFeatureExtractor.from_pretrained(model_path)
model = AutoModelForAudioClassification.from_pretrained(model_path)
model.eval()
print("Model loaded perfectly with its classification head!")
print("Target Class Mapping:", model.config.id2label)
print("=" * 60)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""

    if request.method == "POST":
        if "audio" in request.files:
            audio = request.files["audio"]

            if audio.filename != "":
                _, ext = os.path.splitext(audio.filename)
                uploaded_path = f"uploaded_audio{ext}"
                audio.save(uploaded_path)

                try:
                    
                    sound = AudioSegment.from_file(uploaded_path)
                    sound = sound.set_frame_rate(16000).set_channels(1)
                    
                    MAX_DURATION_MS = 3000 
                    if len(sound) > MAX_DURATION_MS:
                        sound = sound[:MAX_DURATION_MS]
                    else:
                        sound = sound + AudioSegment.silent(duration=MAX_DURATION_MS - len(sound))

                    speech = np.array(sound.get_array_of_samples(), dtype=np.float32)

                    inputs = feature_extractor(
                        speech,
                        sampling_rate=16000,
                        return_tensors="pt",
                        padding=True,
                        return_attention_mask=True
                    )

                    with torch.no_grad():
                        outputs = model(**inputs)
                        
                        probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
                        
                    
                        prob_not_stressed = float(probabilities[0].item()) * 100   
                        prob_modere       = float(probabilities[1].item()) * 100   
                        prob_stressed     = float(probabilities[2].item()) * 100   
                        
                        stress_score = (probabilities[1].item() * 0.5 + probabilities[2].item() * 1.0) * 100
                        score_value = round(float(stress_score), 2)

                        print("\n" + ">"*15 + " MULTI-CLASS DIAGNOSTICS " + "<"*15)
                        print(f"Prob [Not Stressed / Non Stressé]: {prob_not_stressed:.2f}%")
                        print(f"Prob [Modéré / Moderate]:          {prob_modere:.2f}%")
                        print(f"Prob [Stressed / Stressé]:         {prob_stressed:.2f}%")
                        print(f"Calculated Stress Score:           {score_value}%")
                        print(">"*55 + "\n")

                    if score_value > 70:
                        status = "Stressed "
                    elif score_value > 35:
                        status = "Modérément Stressé "
                    else:
                        status = "Not Stressed "

                    prediction = f"Stress Score: {score_value}% ({status})"

                except Exception as e:
                    prediction = f"Error processing audio: {str(e)}"
                
                finally:
                    if os.path.exists(uploaded_path):
                        try:
                            os.remove(uploaded_path)
                        except Exception:
                            pass

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)