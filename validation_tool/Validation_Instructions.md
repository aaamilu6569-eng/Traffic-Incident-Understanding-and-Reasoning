# Annotation Validation Instructions

This guide describes the manual review procedure for traffic incident video annotations using the provided browser-based validation tool.

## 1. Open the validation tool

Place [`index.html`](index.html) and [`script.js`](script.js) in the same folder. Open `index.html` in a web browser.

## 2. Load the annotations and videos

Select the corresponding annotation Excel file and video folder in the interface. Once loaded, the tool displays the video and its associated text description for review.

## 3. Review and correct the description

Play the video and directly edit any portion of the text description that does not match the video.

**Accuracy is the primary requirement.** Check vehicle color, behavior, type, and position, among other details, and correct any errors.

**Keep traffic incident terminology consistent.** Use the established annotation terms:

| English reference | Chinese annotation term |
| --- | --- |
| Traffic accident | 交通事故 |
| Two-wheeled vehicle intrusion | 二轮车闯入 |
| Lane-occupying construction | 占道施工 |
| Spilled objects | 抛洒物 |
| Congestion | 拥堵 |
| Abnormal parking | 异常停车 |

Do not replace established key terms with alternatives. For example, do not change “二轮车辆闯入” (two-wheeled vehicle intrusion) to “摩托车闯入” (motorcycle intrusion).

Submitted results will be sampled and rechecked. A group's validation results are considered accepted only when the recheck meets the required standard.

## 4. Select the environment and location

Select the applicable options under **视频所处环境** (Video environment) and **视频所处地点** (Video location). After finishing the current video, click **下一个** (Next).

## 5. Export and verify the results

Click **导出校核结果 (Excel)** (Export validation results) when ready to save the reviewed results.

Open the exported Excel file and inspect the **是否修改** (Modification flag) column. A value of `1` indicates that a modification has been recorded. A value of `0` does not by itself indicate a failed export; it may correspond to an unchanged annotation.

---

This Markdown guide is adapted from the original Chinese validation instructions. The original embedded screenshots are not reproduced; the Chinese interface labels are retained for reference.
