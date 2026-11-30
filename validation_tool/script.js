const excelInput = document.getElementById('excel-file');
const videoInput = document.getElementById('video-files');
const videoPlayer = document.getElementById('video-player');
const descriptionTextarea = document.getElementById('description-text');
const prevBtn = document.getElementById('prev-btn');
const nextBtn = document.getElementById('next-btn');
const saveBtn = document.getElementById('save-btn');
const exportBtn = document.getElementById('export-btn');
const videoList = document.getElementById('video-list');

let videoData = [];
let videoFiles = [];
let currentVideoIndex = 0;

// 加载Excel文件
excelInput.addEventListener('change', (event) => {
    const file = event.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (e) => {
        const data = new Uint8Array(e.target.result);
        const workbook = XLSX.read(data, { type: 'array' });
        const sheetName = workbook.SheetNames[0];
        const worksheet = workbook.Sheets[sheetName];
        videoData = XLSX.utils.sheet_to_json(worksheet, { header: 1 }).slice(1).map(row => ({
            name: row[0],
            description: row[1]
        }));
        renderVideoList();
    };
    reader.readAsArrayBuffer(file);
});

// 加载视频文件
videoInput.addEventListener('change', (event) => {
    videoFiles = Array.from(event.target.files);
    updatePlayerAndDescription();
});

// 更新视频播放器和描述
function updatePlayerAndDescription() {
    if (videoData.length === 0 || videoFiles.length === 0) return;

    // 找到当前视频文件
    const currentVideoInfo = videoData[currentVideoIndex];
    const videoFile = videoFiles.find(file => file.name.includes(currentVideoInfo.name));

    if (videoFile) {
        const videoURL = URL.createObjectURL(videoFile);
        videoPlayer.src = videoURL;
        descriptionTextarea.value = currentVideoInfo.description;
        
        // 标记当前列表项
        const listItems = videoList.querySelectorAll('li');
        listItems.forEach((li, index) => {
            li.classList.remove('active');
            if (index === currentVideoIndex) {
                li.classList.add('active');
            }
        });
    } else {
        console.error(`Video file for ${currentVideoInfo.name} not found.`);
        // 可以选择清空或显示错误信息
        videoPlayer.src = '';
        descriptionTextarea.value = '视频文件未找到';
    }
}

// 渲染视频列表
function renderVideoList() {
    videoList.innerHTML = '';
    videoData.forEach((item, index) => {
        const li = document.createElement('li');
        li.textContent = item.name;
        li.addEventListener('click', () => {
            saveCurrentDescription();
            currentVideoIndex = index;
            updatePlayerAndDescription();
        });
        videoList.appendChild(li);
    });
    // 初始加载第一个视频
    if (videoData.length > 0 && videoFiles.length > 0) {
        updatePlayerAndDescription();
    }
}

// 保存当前修改
function saveCurrentDescription() {
    if (videoData.length > 0) {
        videoData[currentVideoIndex].description = descriptionTextarea.value;
    }
}

// 上一个/下一个按钮
prevBtn.addEventListener('click', () => {
    saveCurrentDescription();
    currentVideoIndex = (currentVideoIndex - 1 + videoData.length) % videoData.length;
    updatePlayerAndDescription();
});

nextBtn.addEventListener('click', () => {
    saveCurrentDescription();
    currentVideoIndex = (currentVideoIndex + 1) % videoData.length;
    updatePlayerAndDescription();
});

// 保存按钮
saveBtn.addEventListener('click', saveCurrentDescription);

// 导出功能
exportBtn.addEventListener('click', () => {
    saveCurrentDescription(); // 确保最后一项也被保存
    const exportData = [
        ['视频名称', '文字描述'],
        ...videoData.map(item => [item.name, item.description])
    ];

    const worksheet = XLSX.utils.aoa_to_sheet(exportData);
    const workbook = XLSX.utils.book_new();
    XLSX.utils.book_append_sheet(workbook, worksheet, '视频描述');
    XLSX.writeFile(workbook, '视频描述_校核结果.xlsx');
});