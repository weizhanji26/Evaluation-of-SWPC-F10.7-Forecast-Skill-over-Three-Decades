# -*- coding: utf-8 -*-
import os
import re
import csv
from datetime import datetime, timedelta

# 设置主文件夹路径
# main_folder_path = r"c:/Users/hgd/traefolder/solarfluxevaluate"
# output_file = r"c:/Users/hgd/traefolder/solarfluxevaluate/solarflux_1996_2024.csv"
main_folder_path = r"C:\Users\hgd\traefolder\solarfluxevaluate2026"
output_file = r"C:\Users\hgd\traefolder\solarfluxevaluate2026/solarflux_1996_2025.csv"
missing_dates_file = r"C:\Users\hgd\traefolder\solarfluxevaluate2026/missing_dates.txt"
start_year = 1996
end_year = 2025

# 创建输出CSV文件
with open(output_file, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    # 写入表头
    writer.writerow(['Date', 'Observed Value', '1-Day Forecast', '2-Day Forecast', '3-Day Forecast'])
    
    # 要处理的年份列表

    years = [str(year) for year in range(start_year, end_year + 1)]

    # 存储所有文件路径的列表
    all_files = []
    # 存储所有实际找到的日期
    found_dates = []
    # 存储所有缺失的日期
    missing_dates = []
    
    # 遍历所有年份文件夹
    for year in years:
        year_folder = os.path.join(main_folder_path, f"{year}_RSGA")
        if os.path.exists(year_folder):
            # 获取该年份文件夹中所有txt文件（文件名必须以YYYYMMDD格式开头）
            year_files = []  # 初始化year_files列表
            for f in os.listdir(year_folder):
                if f.endswith('.txt') and len(f) >= 8:
                    # 尝试解析文件名开头的8个字符为日期
                    try:
                        # 检查文件名开头是否为有效的日期格式
                        date_str = f[:8]
                        # 验证日期格式是否正确
                        datetime.strptime(date_str, '%Y%m%d')
                        # 确保日期的年份与文件夹年份一致
                        if date_str.startswith(year):
                            year_files.append(os.path.join(year_folder, f))
                    except ValueError:
                        # 文件名开头不是有效的日期格式，跳过
                        pass
            all_files.extend(year_files)
    
    # 按文件名排序（按日期排序）
    all_files.sort()
    
    # 处理每个文件
    for file_path in all_files:
        file_name = os.path.basename(file_path)
        
        # 从文件名提取日期 (格式: YYYYMMDD)
        date_str = file_name[:8]
        # 将找到的日期添加到列表中
        found_dates.append(date_str)
        
        # 初始化变量
        observed_value = None
        predicted_values = [None, None, None]
        
        try:
            # 读取文件内容
            with open(file_path, 'r') as f:
                lines = f.readlines()
            
            # 查找"IV.  Penticton 10.7 cm Flux"所在行
            for i, line in enumerate(lines):
                
                if ("IV." in line and "10.7" in line) or ("IV." in line and "10.7" in line) :
                    # 观测值在接下来的行
                    if i + 1 < len(lines):
                        observed_line = lines[i + 1].strip()
                        print('observed_line')
                        # 提取观测值（不区分大小写匹配）
                        observed_match = re.search(r'observed.*?(\d+)$', observed_line.lower())
                        if observed_match:
                            print(observed_line)
                            observed_value = observed_match.group(1)
                    
                    # 预报值在观测值行的下一行
                    if i + 2 < len(lines):
                        predicted_line = lines[i + 2].strip()
                        # 提取预报值（不区分大小写匹配）
                        predicted_match = re.search(r'predicted.*?(\d+/\d+/\d+)$', predicted_line.lower())
                        if predicted_match:
                            predicted_str = predicted_match.group(1)
                            predicted_values = predicted_str.split('/')
                    
                    break
            
            # 写入CSV
            writer.writerow([date_str, observed_value, predicted_values[0], predicted_values[1], predicted_values[2]])
            print(f"已处理: {file_name}")
            
        except Exception as e:
            print(f"处理文件 {file_name} 时出错: {str(e)}")
            # 写入错误信息
            writer.writerow([date_str, f"Error: {str(e)}", None, None, None])

    # 生成完整的日期范围并检查缺失日期
    if found_dates:
        # 将日期字符串转换为datetime对象并排序
        found_datetimes = sorted([datetime.strptime(d, '%Y%m%d') for d in found_dates])
        start_date = found_datetimes[0]
        end_date = found_datetimes[-1]
        
        # 生成完整的日期范围
        current_date = start_date
        while current_date <= end_date:
            date_str = current_date.strftime('%Y%m%d')
            if date_str not in found_dates:
                missing_dates.append(date_str)
            current_date += timedelta(days=1)
        
        # 输出缺失的日期
        if missing_dates:
            print(f"\n发现以下日期的文件缺失:")
            for date in missing_dates:
                print(f"  - {date}")
            print(f"共缺失 {len(missing_dates)} 个文件")
        else:
            print(f"\n所有日期的文件都已找到，没有缺失！")
    else:
        print(f"\n未找到任何数据文件！")

# 将缺失的日期写入文本文件

with open(missing_dates_file, 'w') as f:
    for date in missing_dates:
        f.write(f"{date}\n")

print(f"\n数据提取完成！结果保存在: {output_file}")
print(f"缺失的日期已保存到: {missing_dates_file}")
