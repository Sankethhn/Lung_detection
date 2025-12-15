document.addEventListener('DOMContentLoaded', function() {
    // DOM Elements
    const fileInput = document.getElementById('ct_image');
    const dropZone = document.getElementById('dropZone');
    const browseBtn = document.getElementById('browseBtn');
    const previewImg = document.getElementById('preview_img');
    const previewRow = document.getElementById('preview_row');
    const removeImageBtn = document.getElementById('removeImage');
    const uploadForm = document.getElementById('upload_form');
    const fileInfo = document.getElementById('fileInfo');
    const uploadContent = document.querySelector('.upload-content');
    
    // Constants
    const MAX_FILE_SIZE = 10 * 1024 * 1024; // 10MB in bytes
    const ALLOWED_TYPES = ['image/jpeg', 'image/png'];

    // Toggle drop zone highlight
    const highlight = (element) => {
        element.classList.add('dragover');
    };

    const unhighlight = (element) => {
        element.classList.remove('dragover');
    };

    // Handle file selection
    const handleFiles = (files) => {
        const file = files[0];
        
        // Reset previous state and validation
        fileInput.files = files;
        fileInput.setCustomValidity('');
        
        // Validate file
        if (!file) return;
        
        // Check file type
        if (!ALLOWED_TYPES.includes(file.type)) {
            const errorMsg = 'Invalid file type. Please upload a JPEG or PNG image.';
            fileInput.setCustomValidity(errorMsg);
            showAlert(errorMsg, 'danger');
            return;
        }
        
        // Check file size
        if (file.size > MAX_FILE_SIZE) {
            const errorMsg = `File is too large. Maximum size is ${formatFileSize(MAX_FILE_SIZE)}.`;
            fileInput.setCustomValidity(errorMsg);
            showAlert(errorMsg, 'danger');
            return;
        }
        
        // Update UI
        updateFileInfo(file);
        
        // Show preview
        showImagePreview(file);
    };
    
    // Update file information display
    const updateFileInfo = (file) => {
        fileInfo.innerHTML = `
            <div class="d-flex align-items-center justify-content-between">
                <div class="text-truncate me-2">
                    <i class="fas fa-file-image text-primary me-2"></i>
                    <span class="fw-medium">${file.name}</span>
                </div>
                <span class="badge bg-light text-dark">${formatFileSize(file.size)}</span>
            </div>
            <div class="progress mt-2" style="height: 4px;">
                <div class="progress-bar bg-success" role="progressbar" style="width: 100%"></div>
            </div>
        `;
    };
    
    // Show image preview
    const showImagePreview = (file) => {
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImg.src = e.target.result;
            previewImg.style.display = 'block';
            previewRow.style.display = 'block';
            
            // Add animation
            previewImg.classList.add('animate__animated', 'animate__fadeIn');
            
            // Scroll to preview
            setTimeout(() => {
                previewRow.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            }, 300);
        };
        reader.readAsDataURL(file);
    };
    
    // Format file size
    const formatFileSize = (bytes) => {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    };
    
    // Show alert message
    const showAlert = (message, type = 'info') => {
        // Remove existing alerts
        document.querySelectorAll('.alert').forEach(alert => alert.remove());
        
        const alertDiv = document.createElement('div');
        alertDiv.className = `alert alert-${type} alert-dismissible fade show`;
        alertDiv.role = 'alert';
        alertDiv.innerHTML = `
            <div class="d-flex align-items-center">
                <i class="fas ${type === 'danger' ? 'fa-exclamation-circle' : 'fa-info-circle'} me-2"></i>
                <div>${message}</div>
                <button type="button" class="btn-close ms-auto" data-bs-dismiss="alert" aria-label="Close"></button>
            </div>
        `;
        
        // Insert after the form
        uploadForm.parentNode.insertBefore(alertDiv, uploadForm.nextSibling);
        
        // Auto-remove after 5 seconds
        setTimeout(() => {
            alertDiv.classList.remove('show');
            setTimeout(() => alertDiv.remove(), 150);
        }, 5000);
    };
    
    // Initialize tooltips
    const initTooltips = () => {
        const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
        tooltipTriggerList.map(function (tooltipTriggerEl) {
            return new bootstrap.Tooltip(tooltipTriggerEl);
        });
    };
    
    // Event Listeners
    if (browseBtn) {
        browseBtn.addEventListener('click', (e) => {
            e.preventDefault();
            fileInput.click();
        });
    }
    
    if (fileInput) {
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length) {
                handleFiles(e.target.files);
            }
        });
    }
    
    if (removeImageBtn) {
        removeImageBtn.addEventListener('click', () => {
            resetFileInput();
        });
    }
    
    // Reset file input
    const resetFileInput = () => {
        fileInput.value = '';
        previewImg.src = '#';
        previewImg.style.display = 'none';
        previewRow.style.display = 'none';
        fileInfo.innerHTML = `
            <div>Supported formats: .png, .jpg, .jpeg</div>
            <div>Maximum file size: 10MB</div>
        `;
        fileInput.setCustomValidity('');
    };
    
    // Drag and drop events
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });
    
    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }
    
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => highlight(dropZone), false);
    });
    
    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => unhighlight(dropZone), false);
    });
    
    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length) {
            handleFiles(files);
        }
    }, false);
    
    // Form submission
    if (uploadForm) {
        uploadForm.addEventListener('submit', function(e) {
            if (!fileInput.files.length) {
                e.preventDefault();
                showAlert('Please select a CT scan image to upload.', 'danger');
                return false;
            }
            
            // Show loading state
            const submitBtn = uploadForm.querySelector('button[type="submit"]');
            const originalBtnText = submitBtn.innerHTML;
            submitBtn.disabled = true;
            submitBtn.innerHTML = `
                <span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>
                Analyzing CT Scan...
            `;
            
            // Add loading class to form
            uploadForm.classList.add('form-loading');
            
            // Reset button state after form submission (in case of validation errors)
            setTimeout(() => {
                if (!uploadForm.checkValidity()) {
                    submitBtn.disabled = false;
                    submitBtn.innerHTML = originalBtnText;
                    uploadForm.classList.remove('form-loading');
                }
            }, 5000);
            
            return true;
        });
    }
    
    // Initialize components
    initTooltips();
});
