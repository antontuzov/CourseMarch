import { courseStructure } from '../src/data/courseData';

// Simple test without testing framework
console.log('Testing course data...');

// Test course title
if (courseStructure.title === 'Complete AI/ML Developer: From Mathematics to Production') {
  console.log('✓ Course title is correct');
} else {
  console.error('✗ Course title is incorrect');
}

// Test number of modules
if (courseStructure.modules.length === 4) {
  console.log('✓ Correct number of modules (4)');
} else {
  console.error('✗ Incorrect number of modules');
}

// Test module titles
const moduleTitles = courseStructure.modules.map(module => module.title);
const expectedTitles = ['MATHEMATICAL FOUNDATIONS', 'MACHINE LEARNING FUNDAMENTALS', 'DEEP LEARNING', 'PRODUCTION AND DEPLOYMENT'];
const hasAllTitles = expectedTitles.every(title => moduleTitles.includes(title));

if (hasAllTitles) {
  console.log('✓ All module titles are correct');
} else {
  console.error('✗ Some module titles are missing');
}

// Test number of weeks per module
const allModulesHaveThreeWeeks = courseStructure.modules.every(module => module.weeks.length === 3);

if (allModulesHaveThreeWeeks) {
  console.log('✓ All modules have correct number of weeks (3)');
} else {
  console.error('✗ Some modules have incorrect number of weeks');
}

console.log('Course data test completed.');