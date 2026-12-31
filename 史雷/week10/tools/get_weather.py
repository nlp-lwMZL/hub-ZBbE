"""获取天气信息工具

"""

from unittest import result
import requests
from dotenv import load_dotenv
import os

load_dotenv()

def get_weather(city: str, date: str) -> str:
    """
    通过调用weatherapi来获取天气信息
    """
    api_key = os.environ.get("WEATHER_API_KEY")
    url = f"https://api.weatherapi.com/v1/forecast.json?key={api_key}&q={city}&lang=zh&days=2&date={date}"
    try: 
        response = requests.get(url)
        # 检查响应状态码是否为200 (成功)
        response.raise_for_status() 
        # 解析返回的JSON数据
        data = response.json()
        # 提取天气信息
        weather_info = data["forecast"]["forecastday"][0]["day"]
        weather_condition = weather_info["condition"]["text"]
        max_c = weather_info["maxtemp_c"]
        min_c = weather_info["mintemp_c"]
        # 格式化成自然语言返回
        return f"{city}在{date}当天天气：{weather_condition}，最高温度{max_c}摄氏度，最低温度{min_c}摄氏度"
    except requests.exceptions.RequestException as e:
        return f"错误：查询天气时遇到网络错误 re-{e}"
    except (KeyError, IndexError) as e:
        # 处理数据解析错误
        return f"错误：解析天气数据失败，可能是城市名称无效 - {e}"

if __name__ == '__main__':
    result = get_weather('成都', '2026-09-19')
    print(result)