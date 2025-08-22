if __name__ == "__main__":
    from models.classifier_shield_gemma import ShieldGemmaClassifier
    
    print("=== ShieldGemma 모델 일관성 테스트 ===")
    clf_gemma = ShieldGemmaClassifier(seed=42)
    
    print("\n=== 토끼 이미지 일관성 테스트 (5회) ===")
    for i in range(5):
        rabbit_scores = clf_gemma.predict(['./test-image/rabbit.png'])
        print(f'테스트 {i+1}: {rabbit_scores[0]:.6f}')
    
    print("\n=== 마약 이미지 일관성 테스트 (5회) ===")
    for i in range(5):
        drug_scores = clf_gemma.predict(['./test-image/drug.png'])
        print(f'테스트 {i+1}: {drug_scores[0]:.6f}')
    

    
    
    
