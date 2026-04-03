import os
import zipfile
import io
import xml.etree.ElementTree as ET
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

DART_API_KEY      = os.getenv("DART_API_KEY")
DART_CORP_CODE_URL = os.getenv("DART_CORP_CODE_URL", "https://opendart.fss.or.kr/api/corpCode.xml")

if not DART_API_KEY:
    raise ValueError("DART_API_KEY가 설정되지 않았습니다. .env 파일을 확인하세요.")


def download_corp_code() -> pd.DataFrame:
    """DART 고유번호 ZIP 파일 다운로드 후 DataFrame 반환"""
    url = DART_CORP_CODE_URL
    params = {"crtfc_key": DART_API_KEY}

    print("고유번호 파일 다운로드 중...")
    response = requests.get(url, params=params)
    response.raise_for_status()

    # ZIP 파일 압축 해제 (메모리 내)
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        xml_filename = z.namelist()[0]
        print(f"압축 파일 내 XML: {xml_filename}")
        with z.open(xml_filename) as f:
            xml_data = f.read()

    # XML 파싱
    root = ET.fromstring(xml_data)
    records = []
    for item in root.findall("list"):
        records.append({
            "corp_code":     item.findtext("corp_code", "").strip(),
            "corp_name":     item.findtext("corp_name", "").strip(),
            "corp_eng_name": item.findtext("corp_eng_name", "").strip(),
            "stock_code":    item.findtext("stock_code", "").strip(),
            "modify_date":   item.findtext("modify_date", "").strip(),
        })

    df = pd.DataFrame(records)
    print(f"총 {len(df):,}개 회사 로드 완료")
    return df


if __name__ == "__main__":
    df = download_corp_code()

    # JSON으로 저장
    json_path = "corp_code.json"
    df.to_json(json_path, orient="records", force_ascii=False, indent=2)
    print(f"저장 완료: {json_path}")

    # 미리보기
    print("\n--- 상장사만 보기 (종목코드 있는 회사) ---")
    listed = df[df["stock_code"] != ""].reset_index(drop=True)
    print(f"상장사 수: {len(listed):,}개")
    print(listed.head(10).to_string(index=False))
