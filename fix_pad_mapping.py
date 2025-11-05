import pandas as pd


def analyze_pad_diagnosis():
    """分析PAD-UFES-20的诊断分布"""
    df = pd.read_csv('datasets/PAD_UFES_20/metadata.csv')
    print("PAD-UFES-20完整诊断分布:")
    print(df['diagnostic'].value_counts())

    # 建议的映射关系
    mapping_suggestion = {
        'BCC': '基底细胞癌 (bcc)',
        'ACK': '光化性角化病 (akiec)',
        'NEV': '色素痣 (nv)',
        'SEK': '良性角化病 (bkl)',
        'SCC': '鳞状细胞癌 (需要特殊处理)',
        'MEL': '黑色素瘤 (mel)'
    }

    print("\n建议的映射关系:")
    for code, meaning in mapping_suggestion.items():
        count = len(df[df['diagnostic'] == code])
        print(f"  {code} ({count}张) → {meaning}")


if __name__ == "__main__":
    analyze_pad_diagnosis()