# -*- coding: utf-8 -*-
import csv
import os
from datetime import datetime, timedelta

def process_solarflux_csv(input_file):
    # 读取输入CSV文件
    data = []
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)  # 跳过表头
        for row in reader:
            # 确保行中有足够的数据
            if len(row) >= 5:
                date = row[0]
                observed = row[1]
                forecast1 = row[2]
                forecast2 = row[3]
                forecast3 = row[4]
                data.append((date, observed, forecast1, forecast2, forecast3))
    
    # 生成输出文件
    base_name = os.path.splitext(input_file)[0]
    
    # 文件1: 日期和观测值
    output_file1 = f"{base_name}_observed.csv"
    with open(output_file1, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Date', 'Observed Value'])
        for date, observed, _, _, _ in data:
            writer.writerow([date, observed])
    
    # 文件2: 日期和提前1天预报值
    output_file2 = f"{base_name}_forecast1day.csv"
    with open(output_file2, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Date', '1-Day Forecast'])
        # 第N天的1天预报对应第N+1天的实际值
        for i in range(len(data)):
            current_date_str = data[i][0]
            forecast1 = data[i][2]
            
            # 只有当预报值存在时才写入
            if forecast1 and forecast1 != '':
                try:
                    # 解析当前日期
                    current_date = datetime.strptime(current_date_str, '%Y%m%d')
                    # 计算未来1天日期
                    future_date = current_date + timedelta(days=1)
                    # 格式化为YYYYMMDD
                    future_date_str = future_date.strftime('%Y%m%d')
                    writer.writerow([future_date_str, forecast1])
                except ValueError as e:
                    print(f"日期解析错误: {current_date_str} - {e}")
    
    # 文件3: 日期和提前2天预报值
    output_file3 = f"{base_name}_forecast2day.csv"
    with open(output_file3, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Date', '2-Day Forecast'])
        # 第N天的2天预报对应第N+2天的实际值
        for i in range(len(data)):
            current_date_str = data[i][0]
            forecast2 = data[i][3]
            
            # 只有当预报值存在时才写入
            if forecast2 and forecast2 != '':
                try:
                    # 解析当前日期
                    current_date = datetime.strptime(current_date_str, '%Y%m%d')
                    # 计算未来2天日期
                    future_date = current_date + timedelta(days=2)
                    # 格式化为YYYYMMDD
                    future_date_str = future_date.strftime('%Y%m%d')
                    writer.writerow([future_date_str, forecast2])
                except ValueError as e:
                    print(f"日期解析错误: {current_date_str} - {e}")
    
    # 文件4: 日期和提前3天预报值
    output_file4 = f"{base_name}_forecast3day.csv"
    with open(output_file4, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Date', '3-Day Forecast'])
        # 第N天的3天预报对应第N+3天的实际值
        for i in range(len(data)):
            current_date_str = data[i][0]
            forecast3 = data[i][4]
            
            # 只有当预报值存在时才写入
            if forecast3 and forecast3 != '':
                try:
                    # 解析当前日期
                    current_date = datetime.strptime(current_date_str, '%Y%m%d')
                    # 计算未来3天日期
                    future_date = current_date + timedelta(days=3)
                    # 格式化为YYYYMMDD
                    future_date_str = future_date.strftime('%Y%m%d')
                    writer.writerow([future_date_str, forecast3])
                except ValueError as e:
                    print(f"日期解析错误: {current_date_str} - {e}")
    
    print(f"处理完成！生成了以下文件：")
    print(f"1. {output_file1}")
    print(f"2. {output_file2}")
    print(f"3. {output_file3}")
    print(f"4. {output_file4}")

# 运行程序
if __name__ == "__main__":
    input_file = r"c:/Users/hgd/traefolder/solarfluxevaluate2026/solarflux_1996_2025_filled.csv"
    process_solarflux_csv(input_file)