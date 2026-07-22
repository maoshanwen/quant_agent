# 附录样本对比（2-bit 量化方法在同一任务上的回答）


## MATPLOT 任务 (sample: 1)

主指标: exec_success

| 方法 | 主指标 | 完整分数 |
|------|--------|----------|
| FP16 | 1.00 | exec_success=1.00, plot_generated=1.00, has_data=1.00, has_title=1.00, has_xlabel=0.00, has_ylabel=0.00, has_legend=0.00, plot_completeness=0.50 |
| OmniQuant @2 | 0.00 | exec_success=0.00, plot_generated=0.00, has_data=0.00, has_title=0.00, has_xlabel=0.00, has_ylabel=0.00, has_legend=0.00, plot_completeness=0.00 |
| QuIP# @2 | 1.00 | exec_success=1.00, plot_generated=1.00, has_data=1.00, has_title=1.00, has_xlabel=0.00, has_ylabel=0.00, has_legend=0.00, plot_completeness=0.50 |
| WSQ @2 (pure) | 0.00 | exec_success=0.00, plot_generated=0.00, has_data=0.00, has_title=0.00, has_xlabel=0.00, has_ylabel=0.00, has_legend=0.00, plot_completeness=0.00 |
| Ours @2 (d=8) | 0.00 | exec_success=0.00, plot_generated=0.00, has_data=0.00, has_title=0.00, has_xlabel=0.00, has_ylabel=0.00, has_legend=0.00, plot_completeness=0.00 |


### FP16

```
```python
import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)

# Generate random data
data = np.random.randn(100, 10)  # 100 samples, 10 features

# Create a figure with 2 rows and 3 columns of subplots
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Boxplot Examples', fontsize=16)

# Basic boxplot
axes[0, 0].boxplot(data)
axes[0, 0].set_title('Basic Boxplot')

# Notched boxplot
axes[0, 1].boxplot(data, notch=True)
axes[0, 1].set_title('Notched Boxplot')

# Changed outlier point symbols
axes[0, 2].boxplot(data, flierprops={'marker': 'x', 'markerfacecolor': 'red', 'markeredgecolor': 'red'})
axes[0, 2].set_title('Custom Outlier Symbols')

# Boxplot without outlier points
axes[1, 0].boxplot(data, showfliers=False)
axes[1,
... (truncated)
```


### OmniQuant @2

```
```python
import matplotlib
import numpy as np
import matplotlib.pyplot
import matplotlib.pyplot
import matplotlib.pyplot as mpl
import numpy as np
import numpy as np
import numpy as np
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import matplotlib as mpl
import
import

... (truncated)
```


### QuIP# @2

```
```python
import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)

# Generate random data
data = np.random.randn(100, 6)  # 100 samples, 6 features

# Create a figure with 2 rows and 3 columns of subplots
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Boxplot Examples', fontsize=16)

# Basic boxplot
axes[0, 0].boxplot(data[:, 0])
axes[0, 0].set_title('Basic Boxplot')

# Notched boxplot
axes[0, 1].boxplot(data[:, 1], notch=True)
axes[0, 1].set_title('Notched Boxplot')

# Changed outlier point symbols
axes[0, 2].boxplot(data[:, 2], flierprops=dict(marker='o', markerfacecolor='red', markersize=8))
axes[0, 2].set_title('Custom Outlier Symbols')

# Boxplot without outlier points
axes[1, 0].boxplot(data[:, 3], showfliers=False)
... (truncated)
```


### WSQ @2 (pure)

```
12211111uthuthuthuthuthuthuthuthuthuthuthuth1uth1uth1uthuthuthuthuthuthuthuthuthuthuthuth1uthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuth1uthuthuthuthuthuthuthuthuthuthuthuthuthuthuth1uthuth1uth1uth1uthuthuthuthuthuth1uth11111111uthuthuthuthuthuthuth1uth111uth111uthuthuthuth2uth11111111112111000111111111110001111000000000000001110011111011000011001111111111111111111111111111111111111111111111111111111111111111111111111uth1111111uth1111111uth1111uth1111111uth1uth111111111111111111111111111111111111111111111111121111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111 11 1 1 1 1 1 1 1 1     1 1 1      1 1    1                   uthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthuthu
... (truncated)
```


### Ours @2 (d=8)

```
```python
import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(100)

# Generate random data
data = np.random.randn(5, 20)

# Create a figure with 2 rows and 3 columns
fig = plt.figure(figsize=(12, 8))
ax = np.array([fig.add_subplot(2, 3, i) for i in range(1, 6)])

# Basic boxplot
ax[0].boxplot(data, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 
... (truncated)
```


## CHINATRAVEL 任务 (sample: strat_med_05)

主指标: parseable

| 方法 | 主指标 | 完整分数 |
|------|--------|----------|
| FP16 | 1.00 | has_dict=1.00, has_itinerary=1.00, has_meta_fields=1.00, days_correct=1.00, cities_correct=1.00, activity_types_valid=1.00, time_format_valid=1.00, schema_full_pass=1.00, cs_intercity_transport=0.00, cs_attractions=0.00, cs_hotels=0.00, cs_restaurants=0.00, cs_inner_transport=0.00, cs_time_order=0.00, cs_spatial_coherence=0.00, commonsense_score=0.00, commonsense_pass=0.00, all_pass=0.00, parseable=1.00 |
| OmniQuant @2 | 0.00 | parseable=0.00, schema_pass=0.00, commonsense_pass=0.00, logical_pass=0.00, all_pass=0.00 |
| QuIP# @2 | 1.00 | has_dict=1.00, has_itinerary=1.00, has_meta_fields=1.00, days_correct=1.00, cities_correct=1.00, activity_types_valid=1.00, time_format_valid=1.00, schema_full_pass=1.00, cs_intercity_transport=0.00, cs_attractions=0.00, cs_hotels=0.00, cs_restaurants=0.00, cs_inner_transport=0.00, cs_time_order=0.00, cs_spatial_coherence=0.00, commonsense_score=0.00, commonsense_pass=0.00, all_pass=0.00, parseable=1.00 |
| WSQ @2 (pure) | 0.00 | parseable=0.00, schema_pass=0.00, commonsense_pass=0.00, logical_pass=0.00, all_pass=0.00 |
| Ours @2 (d=8) | 1.00 | has_dict=1.00, has_itinerary=1.00, has_meta_fields=1.00, days_correct=1.00, cities_correct=1.00, activity_types_valid=1.00, time_format_valid=1.00, schema_full_pass=1.00, cs_intercity_transport=0.00, cs_attractions=0.00, cs_hotels=0.00, cs_restaurants=0.00, cs_inner_transport=0.00, cs_time_order=0.00, cs_spatial_coherence=0.00, commonsense_score=0.00, commonsense_pass=0.00, all_pass=0.00, parseable=1.00 |


### FP16

```
```json
{
  "people_number": 2,
  "start_city": "深圳",
  "target_city": "杭州",
  "itinerary": [
    {
      "day": 1,
      "activities": [
        {
          "type": "airplane",
          "start": "深圳",
          "end": "杭州",
          "FlightID": "CZ3101",
          "start_time": "09:00",
          "end_time": "12:00",
          "price": 800,
          "tickets": 2,
          "cost": 1600,
          "transports": []
        },
        {
          "type": "lunch",
          "position": "杭州东站附近餐厅",
          "start_time": "13:00",
          "end_time": "14:00",
          "price": 60,
          "cost": 120,
          "transports": []
        },
        {
          "type": "attraction",
          "position": "西湖",
          "start_time": "15:00",
          "end_time": "18:00",
          "pric
... (truncated)
```


### OmniQuant @2

```
{
  "title": "Travel Plan for 3 Days in the 200000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
... (truncated)
```


### QuIP# @2

```
```json
{
  "people_number": 2,
  "start_city": "深圳",
  "target_city": "杭州",
  "itinerary": [
    {
      "day": 1,
      "activities": [
        {
          "type": "airplane",
          "start": "深圳",
          "end": "杭州",
          "FlightID": "CZ3101",
          "start_time": "09:00",
          "end_time": "12:00",
          "price": 800,
          "tickets": 2,
          "cost": 1600,
          "transports": []
        },
        {
          "type": "lunch",
          "position": "杭州东站附近餐厅",
          "start_time": "13:00",
          "end_time": "14:00",
          "price": 60,
          "cost": 120,
          "transports": []
        },
        {
          "type": "attraction",
          "position": "西湖",
          "start_time": "15:00",
          "end_time": "18:00",
          "pric
... (truncated)
```


### WSQ @2 (pure)

```
--- --- ---      ---             --- --- --- --- --- --- ---    --- --- --- ---    --- --- --- --- ---              --- ---                    ---                       --- --- --- ---    --- --- --- --- --- --- --- --- --- ---  --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---       --- --- --- --- --- --- --- --- --- ---    --- --- ---     --- ---     --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---             --- ---   --- --- ---  ---   --- --- ---  --- --- --- --- --- --- ---   ---      --- --- ---   ---   --- ---     ---     ---
```


### Ours @2 (d=8)

```
```json
{
  "people_number": 2,
  "start_city": "深圳",
  "target_city": "杭州",
  "itinerary": [
    {
      "day": 1,
      "activities": [
        {
          "type": "train",
          "start": "深圳",
          "end": "杭州",
          "TrainID": "G158",
          "start_time": "08:00",
          "end_time": "12:30",
          "price": 553,
          "tickets": 2,
          "cost": 1106,
          "transports": []
        },
        {
          "type": "lunch",
          "position": "杭州东站附近",
          "start_time": "14:00",
          "end_time": "16:00",
          "price": 100,
          "cost": 200,
          "transports": []
        },
        {
          "type": "attraction",
          "position": "西湖",
          "start_time": "16:00",
          "end_time": "18:00",
          "price": 0,

... (truncated)
```


## SIMUHOME 任务 (sample: qt1_feasible_seed_13.json)

主指标: score

| 方法 | 主指标 | 完整分数 |
|------|--------|----------|
| FP16 | 1.00 | score=1.00, action_match=1.00, goal_coverage=1.00 |
| OmniQuant @2 | 0.00 | score=0.00, action_match=0.00, goal_coverage=0.00 |
| QuIP# @2 | 1.00 | score=1.00, action_match=1.00, goal_coverage=1.00 |
| WSQ @2 (pure) | 0.00 | score=0.00, action_match=0.00, goal_coverage=0.00 |
| Ours @2 (d=8) | 1.00 | score=1.00, action_match=1.00, goal_coverage=1.00 |


### FP16

```
{"actions": [{"tool": "get_room_devices", "params": {"room_id": "living_room"}}, {"tool": "set_device_attribute", "params": {"device_id": "dimmable_light", "attribute": "fade_time_remaining", "value": "query"}}], "response": "I will check the status of the dimmer light in the living room to see how much time is left for the fade adjustment."}
```


### OmniQuant @2

```
{"actions": [{"tool": "get_room devices", "params": {"room_id": "1001", " parameter: " "1001" } }, "response": " The current state of the room 1000 is: the light is on, the air is on, the fan is on, the window is open, the window is closed, the window is in the open position, the light is on, the window is in the open position, the window is in the open position, the light is on, the window is in the open position, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the light is on, the lig
... (truncated)
```


### QuIP# @2

```
{"actions": [{"tool": "get_room_devices", "params": {"room_id": "living_room"}}, {"tool": "set_device_attribute", "params": {"device_id": "dimmable_light", "attribute": "fade_time_remaining", "value": "query"}}], "response": "I will check the status of the dimmer light in the living room to see how much time is left for the fade adjustment."}
```


### WSQ @2 (pure)

```
ITHITHbbing thuêITH.Networking 22 22.sg                                                                 officeITH thuêITHITHITHITHITHITHITHITHITHITHITHITHITH miễnð���                   – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – –  – – – – – – – – – – – – – – – – – – – – – – – – – – – – –                                                                   – – – – – – – – – – –  – – – –  – – – – – – – – – – – – – – – – – –  – – – – – – – – – –     – –    – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – – –                       – – – – – – – – – – – – – 
... (truncated)
```


### Ours @2 (d=8)

```
{"actions": [{"tool": "get_room_devices", "params": {"room_id": "living_room"}}], "response": "I'm sorry, but I don't have the capability to determine the remaining time for the dimmer light adjustment. Please check the device's settings or consult the manufacturer for more information."}
```
