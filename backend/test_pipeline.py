if __name__ == "__main__":
    from pipeline import run
    from models.classifier_shield_gemma import ShieldGemmaClassifier
    from models.classifier_huggingface import HuggingFaceNSFWClassifier
    gemma_result = run(video_path='test-video/BigBuckBunny.mp4', classifier=ShieldGemmaClassifier(), test_frames=['./test-image/zombie.png'])
    huggingface_result = run(video_path='test-video/BigBuckBunny.mp4', classifier=HuggingFaceNSFWClassifier(), test_frames=['./test-image/zombie.png'])
    print('gemma_result', gemma_result)
    print('huggingface_result', huggingface_result)
   