# -*- coding: utf-8 -*-
import csv
from datetime import datetime, timedelta

# 输入和输出文件路径
# input_file = r"C:\Users\hgd\traefolder\solarfluxevaluate2026/solarflux_1996_2024.csv"
input_file = r"C:\Users\hgd\traefolder\solarfluxevaluate2026/solarflux_1996_2025.csv"
output_file = r"C:\Users\hgd\traefolder\solarfluxevaluate2026/solarflux_1996_2025_filled.csv"
# 将缺失的日期和数据缺失的日期写入txt文件
missing_dates_file = r"C:\Users\hgd\traefolder\solarfluxevaluate2026/missing_dates_filled.txt"
# 读取原始CSV数据
with open(input_file, 'r') as f:
    reader = csv.reader(f)
    header = next(reader)  # 获取表头
    data = list(reader)  # 获取所有数据行

# 转换数据格式，将日期字符串转换为datetime对象
processed_data = []
for row in data:
    # 跳过空行
    if not row:
        continue
    
    # 处理日期列
    date_str = row[0]
    try:
        date = datetime.strptime(date_str, '%Y%m%d')
    except ValueError:
        print(f"日期格式错误: {date_str}")
        continue
    
    # 添加到处理后的数据列表
    processed_data.append((date, row[1:]))

# 确保数据按日期排序
processed_data.sort(key=lambda x: x[0])

# 填充缺失的日期和缺失的数据
filled_data = []
missing_dates = []  # 记录缺失的日期
missing_data_dates = []  # 记录数据缺失的日期

if processed_data:
    # 添加第一行数据
    filled_data.append((processed_data[0][0], processed_data[0][1]))
    
    # 从第二行开始处理
    for i in range(1, len(processed_data)):
        prev_date, prev_values = filled_data[-1]
        curr_date, curr_values = processed_data[i]
        
        # 检查当前行是否有缺失的数据
        has_missing_data = False
        for value in curr_values:
            if value is None or value == '' or value.strip() == '':
                has_missing_data = True
                break
        
        # 如果有缺失数据，记录该日期并用前一天的数据补全
        if has_missing_data:
            missing_data_dates.append(curr_date)
            # 用前一天的数据补全当前行
            curr_values = prev_values.copy()
        
        # 计算日期差
        days_diff = (curr_date - prev_date).days
        
        # 如果日期连续，添加补全后的当前行
        if days_diff == 1:
            filled_data.append((curr_date, curr_values))
        # 如果日期不连续，填充缺失的日期
        elif days_diff > 1:
            # 填充缺失的日期
            for d in range(1, days_diff):
                missing_date = prev_date + timedelta(days=d)
                filled_data.append((missing_date, prev_values))
                missing_dates.append(missing_date)  # 记录缺失的日期
            # 添加补全后的当前行
            filled_data.append((curr_date, curr_values))

# 将填充后的数据写回CSV文件
with open(output_file, 'w', newline='') as f:
    writer = csv.writer(f)
    # 写入表头
    writer.writerow(header)
    # 写入数据
    for date, values in filled_data:
        date_str = date.strftime('%Y%m%d')
        writer.writerow([date_str] + values)

# 将缺失的日期和数据缺失的日期写入txt文件
# missing_dates_file = r"c:/Users/hgd/traefolder/solarfluxevaluate/missing_dates_filled.txt"
with open(missing_dates_file, 'w') as f:
    f.write("=== 缺失的日期 ===\n")
    for date in missing_dates:
        f.write(f"{date.strftime('%Y%m%d')}\n")
    
    f.write("\n=== 数据缺失的日期 ===\n")
    for date in missing_data_dates:
        f.write(f"{date.strftime('%Y%m%d')}\n")

print(f"数据处理完成！填充后的数据保存在: {output_file}")
print(f"原始数据行数: {len(processed_data)}")
print(f"填充后数据行数: {len(filled_data)}")
print(f"填充了 {len(filled_data) - len(processed_data)} 个缺失日期")
print(f"有 {len(missing_data_dates)} 个日期存在数据缺失")
print(f"缺失信息已保存到: {missing_dates_file}")