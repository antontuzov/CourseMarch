/**
 * Script to verify that all JavaScript files in the AI/ML course are syntactically correct
 */

const fs = require('fs');
const path = require('path');

// Function to recursively find all JavaScript files
function findJsFiles(dir) {
    let results = [];
    const list = fs.readdirSync(dir);
    
    list.forEach(file => {
        file = path.resolve(dir, file);
        const stat = fs.statSync(file);
        
        if (stat && stat.isDirectory()) {
            // Skip node_modules and other unnecessary directories
            if (!file.includes('node_modules') && !file.includes('.git')) {
                results = results.concat(findJsFiles(file));
            }
        } else {
            if (file.endsWith('.js')) {
                results.push(file);
            }
        }
    });
    
    return results;
}

// Function to test if a JavaScript file is syntactically correct
function testJsFile(filePath) {
    try {
        // Read the file content
        const content = fs.readFileSync(filePath, 'utf8');
        
        // Try to parse the JavaScript
        new Function(content);
        
        console.log(`✅ ${path.relative(__dirname, filePath)} - OK`);
        return true;
    } catch (error) {
        console.log(`❌ ${path.relative(__dirname, filePath)} - ERROR: ${error.message}`);
        return false;
    }
}

// Main verification function
function verifyAllJsFiles() {
    console.log("Verifying all JavaScript files in the AI/ML course...\n");
    
    const jsFiles = findJsFiles(__dirname);
    let passed = 0;
    let failed = 0;
    
    jsFiles.forEach(file => {
        if (testJsFile(file)) {
            passed++;
        } else {
            failed++;
        }
    });
    
    console.log(`\nVerification complete:`);
    console.log(`✅ ${passed} files passed`);
    console.log(`❌ ${failed} files failed`);
    
    if (failed === 0) {
        console.log(`\n🎉 All JavaScript files are syntactically correct!`);
        return true;
    } else {
        console.log(`\n⚠️  Some files have syntax errors. Please review the errors above.`);
        return false;
    }
}

// Run the verification
verifyAllJsFiles();