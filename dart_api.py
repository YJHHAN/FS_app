import os
from dotenv import load_dotenv
import requests

# .env 파일에서 환경 변수 로드
load_dotenv()

DART_API_KEY  = os.getenv("DART_API_KEY")
DART_COMPANY_URL = os.getenv("DART_COMPANY_URL", "https://opendart.fss.or.kr/api/company.json")
DART_ALL_URL     = os.getenv("DART_ALL_URL",     "https://opendart.fss.or.kr/api/fnlttSinglAcntAll.json")

if not DART_API_KEY:
    raise ValueError("DART_API_KEY가 설정되지 않았습니다. .env 파일을 확인하세요.")


def get_company_code(corp_name: str) -> str | None:
    """회사명으로 DART 고유번호(corp_code) 조회"""
    url = DART_COMPANY_URL
    params = {
        "crtfc_key": DART_API_KEY,
        "corp_name": corp_name,
    }
    response = requests.get(url, params=params)
    data = response.json()

    if data.get("status") == "000" and data.get("list"):
        return data["list"][0]["corp_code"]
    return None


def get_financial_statements(corp_code: str, year: str, report_code: str = "11011"):
    """
    재무제표 조회

    Parameters
    ----------
    corp_code   : DART 고유번호 (8자리)
    year        : 사업연도 (예: "2023")
    report_code : 보고서 코드
                  11011 = 사업보고서(연간)
                  11012 = 반기보고서
                  11013 = 1분기보고서
                  11014 = 3분기보고서
    """
    url = DART_ALL_URL
    params = {
        "crtfc_key": DART_API_KEY,
        "corp_code": corp_code,
        "bsns_year": year,
        "reprt_code": report_code,
        "fs_div": "CFS",  # CFS: 연결재무제표 / OFS: 별도재무제표
    }
    response = requests.get(url, params=params)
    return response.json()


if __name__ == "__main__":
    # 사용 예시: 삼성전자 2023년 재무제표 조회
    company = "삼성전자"
    corp_code = get_company_code(company)

    if corp_code:
        print(f"{company} corp_code: {corp_code}")
        data = get_financial_statements(corp_code, year="2023")
        print(f"status: {data.get('status')}, message: {data.get('message')}")
    else:
        print(f"{company}의 corp_code를 찾을 수 없습니다.")
