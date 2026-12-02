import sys
import random
from PyQt5.QtWidgets import (QApplication, QMainWindow, QPushButton, 
                             QVBoxLayout, QWidget, QLabel)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPainter, QColor, QBrush
from pandas import pivot
from testlist import generate_test_list
import time
import numpy as np

# Basisklasse für Sortieralgorithmen
class SortingAlgorithmBase:
    def __init__(self, array, canvas):
        self.array = array
        self.canvas = canvas
        self.n = len(array)
        self.operations = 0

    def mark(self, indices, color='red'):
        self.canvas.color_array = ['blue'] * self.n
        if isinstance(indices, int):
            indices = [indices]
        for idx in indices:
            if 0 <= idx < self.n:
                self.canvas.color_array[idx] = color

    def mark_green(self, idx):
        self.canvas.color_array = ['blue'] * self.n
        if 0 <= idx < self.n:
            self.canvas.color_array[idx] = 'green'


# Canvas zum Zeichnen der Balken
class SortingCanvas(QWidget):
    def __init__(self):
        super().__init__()
        self.array = []
        self.color_array = []
        self.generate_array()
        
    def generate_array(self, size=12):
        self.array = generate_test_list(size=size, min_value=1, max_value=400)
        self.color_array = ['blue'] * len(self.array)
        self.update()
    
    def paintEvent(self, a0):
        painter = QPainter(self)
        width = self.width()
        height = self.height()
        
        if not self.array:
            return
            
        bar_width = width / len(self.array)
        
        for i, value in enumerate(self.array):
            # Farbe setzen
            if self.color_array[i] == 'red':
                painter.setBrush(QBrush(QColor(255, 0, 0)))
            elif self.color_array[i] == 'green':
                painter.setBrush(QBrush(QColor(0, 255, 0)))
            else:
                painter.setBrush(QBrush(QColor(100, 149, 237)))
            
            # Balken zeichnen
            x = i * bar_width
            bar_height = (value / 400) * height
            y = height - bar_height
            painter.drawRect(int(x), int(y), int(bar_width - 1), int(bar_height))

class bogosort(SortingAlgorithmBase): 
    def __init__(self, array, canvas):
        super().__init__(array, canvas)
        self.nearly_hits = 0

    def count_misplaced(self):
        misplaced = 0
        for i in range(len(self.array) - 1):
            if self.array[i] > self.array[i + 1]:
                misplaced += 1
        return misplaced

    def is_sorted(self):
        for i in range(len(self.array) - 1):
            if self.array[i] > self.array[i + 1]:
                return False
        return True

    def bogosort_generator(self):
        while not self.is_sorted():
            random.shuffle(self.array)
            self.operations += 1
            # Nearly hit check
            if self.count_misplaced() == 2:
                self.nearly_hits += 1
            # Markiere das gesamte Array rot
            self.mark(range(len(self.array)), 'red')
            yield
        # Markiere das gesamte Array grün wenn sortiert
        self.canvas.color_array = ['green'] * len(self.array)
        yield

class SlowrSort(SortingAlgorithmBase):
    def __init__(self, array, canvas):
        super().__init__(array, canvas)

    def slow_sort_generator(self, i, j):
        if i >= j:
            return
        mid = (i + j) // 2
        yield from self.slow_sort_generator(i, mid)
        yield from self.slow_sort_generator(mid + 1, j)
        if self.array[mid] > self.array[j]:
            # Markiere die zu tauschenden Elemente
            self.mark([mid, j], 'red')
            yield
            # Tausche
            self.array[mid], self.array[j] = self.array[j], self.array[mid]
            self.operations += 1
            yield
        yield from self.slow_sort_generator(i, j - 1)

# Binary Tree Sort Algorithmus
class Binary_Tree_Sort(SortingAlgorithmBase):
    def __init__(self, array, canvas):
        super().__init__(array, canvas)
        self.tree = None
        self.sorted_index = 0

    class TreeNode:
        def __init__(self, key):
            self.left = None
            self.right = None
            self.val = key

    def insert(self, root, key):
        if root is None:
            return self.TreeNode(key)
        else:
            if key < root.val:
                root.left = self.insert(root.left, key)
            else:
                root.right = self.insert(root.right, key)
        return root

    def inorder_traversal(self, root):
        if root:
            yield from self.inorder_traversal(root.left)
            # Markiere das aktuelle Element
            self.mark(self.sorted_index, 'red')
            yield
            self.array[self.sorted_index] = root.val
            self.sorted_index += 1
            yield from self.inorder_traversal(root.right)

    def tree_sort_generator(self):
        # Baue den Baum
        self.tree = None
        for value in self.array:
            self.tree = self.insert(self.tree, value)
            self.operations += 1
            yield
        
        # Inorder Traversal für sortierte Ausgabe
        yield from self.inorder_traversal(self.tree)

# BucketSort Algorithmus
class BucketSort(SortingAlgorithmBase):
    def __init__(self, array, canvas):
        super().__init__(array, canvas)

    def bucket_sort_generator(self, bucket_size=5):
        if self.n == 0:
            return
        
        # Finde Minimum und Maximum
        min_value = min(self.array)
        max_value = max(self.array)
        
        # Initialisiere Buckets
        bucket_count = (max_value - min_value) // bucket_size + 1
        buckets = [[] for _ in range(bucket_count)]
        
        # Verteile Elemente auf Buckets
        for i in range(self.n):
            index = (self.array[i] - min_value) // bucket_size
            buckets[index].append(self.array[i])
            self.operations += 1
            self.mark(i, 'red')
            yield
        
        # Sortiere jeden Bucket und füge zurück ins Array
        sorted_index = 0
        for bucket in buckets:
            bucket.sort()
            self.operations += len(bucket)
            for value in bucket:
                self.array[sorted_index] = value
                self.operations += 1
                self.mark_green(sorted_index)
                yield
                sorted_index += 1

# MergeSort Algorithmus
class mergeSort(SortingAlgorithmBase):
    def __init__(self, array, canvas):
        super().__init__(array, canvas)

    def merge_sort_generator(self, left=0, right=None):
        if right is None:
            right = self.n - 1

        if left < right:
            mid = (left + right) // 2
            yield from self.merge_sort_generator(left, mid)
            yield from self.merge_sort_generator(mid + 1, right)
            yield from self.merge(left, mid, right)

    def merge(self, left, mid, right):
        left_copy = self.array[left:mid + 1]
        right_copy = self.array[mid + 1:right + 1]
        left_index, right_index = 0, 0
        sorted_index = left

        while left_index < len(left_copy) and right_index < len(right_copy):
            self.mark([sorted_index, left + left_index, mid + 1 + right_index], 'red')
            yield
            self.operations += 1
            if left_copy[left_index] <= right_copy[right_index]:
                self.array[sorted_index] = left_copy[left_index]
                left_index += 1
            else:
                self.array[sorted_index] = right_copy[right_index]
                right_index += 1
            sorted_index += 1

        while left_index < len(left_copy):
            self.mark(sorted_index, 'red')
            self.array[sorted_index] = left_copy[left_index]
            left_index += 1
            sorted_index += 1
            self.operations += 1
            yield

        while right_index < len(right_copy):
            self.mark(sorted_index, 'red')
            self.array[sorted_index] = right_copy[right_index]
            right_index += 1
            sorted_index += 1
            self.operations += 1
            yield

# QuickSort Algorithmus
class QuickSort(SortingAlgorithmBase):
    def __init__(self, array, canvas):
        super().__init__(array, canvas)

    def quick_sort_generator(self, low=0, high=None):
        if high is None:
            high = self.n - 1

        if low < high:
            pi = yield from self.partition(low, high)
            yield from self.quick_sort_generator(low, pi - 1)
            yield from self.quick_sort_generator(pi + 1, high)

    def partition(self, low, high):
        pivot = self.array[high]
        i = low - 1
        for j in range(low, high):
            self.operations += 1
            self.mark([j, high], 'red')
            if i >= 0:
                self.canvas.color_array[i] = 'green'
            yield
            if self.array[j] < pivot:
                i += 1
                self.array[i], self.array[j] = self.array[j], self.array[i]
                # Markiere nach dem Tausch
                self.mark([i, j], 'red')
                yield
        self.array[i + 1], self.array[high] = self.array[high], self.array[i + 1]
        self.mark_green(i + 1)
        yield
        return i + 1
    
# SelectionSort Algorithmus
class SelectionSort(SortingAlgorithmBase):
    def __init__(self, array, canvas):
        super().__init__(array, canvas)

    def selection_sort_generator(self):
        for i in range(self.n):
            min_idx = i
            # Markiere das aktuelle Minimum
            self.mark(min_idx, 'red')
            self.operations += 1
            yield
            
            for j in range(i + 1, self.n):
                # Markiere das zu vergleichende Element
                self.mark(j, 'yellow')
                self.operations += 1
                yield
                
                if self.array[j] < self.array[min_idx]:
                    min_idx = j
                    # Aktualisiere das Minimum
                    self.mark(min_idx, 'red')
                    self.operations += 1
                    yield
            
            # Tausche das gefundene Minimum mit dem ersten Element
            self.array[i], self.array[min_idx] = self.array[min_idx], self.array[i]
            # Markiere das sortierte Element grün
            self.mark_green(i)
            self.operations += 1
            yield

# InsertionSort Algorithmus
class InsertionSort(SortingAlgorithmBase):
    def __init__(self, array, canvas):
        super().__init__(array, canvas)

    def insertion_sort_generator(self):
        for i in range(1, self.n):
            key = self.array[i]
            j = i - 1
            # Farben zurücksetzen und aktuelles Element markieren
            self.mark(i, 'red')
            self.operations += 1
            yield
            while j >= 0 and self.array[j] > key:
                self.array[j + 1] = self.array[j]
                self.mark([j, j + 1], 'yellow')
                self.operations += 1
                yield
                j -= 1
            self.array[j + 1] = key
            self.mark_green(j + 1)
            self.operations += 1
            yield


# Bubblesort Algorithmus
class Bubblesort(SortingAlgorithmBase):
    def __init__(self, array, canvas):
        super().__init__(array, canvas)

    def bubble_sort_generator(self):
        for i in range(self.n):
            for j in range(0, self.n - i - 1):
                # Markiere die beiden zu vergleichenden Elemente rot
                self.mark([j, j + 1], 'red')
                self.operations += 1
                yield
                
                if self.array[j] > self.array[j + 1]:
                    # Tausche
                    self.array[j], self.array[j + 1] = self.array[j + 1], self.array[j]
                    self.operations += 1
                    yield


# Visualisierungs-Fenster (öffnet sich bei Button-Click)
class SortingVisualizer(QMainWindow):
    def __init__(self, algorithm):
        super().__init__()
        self.setWindowTitle(f"{algorithm} Visualisierung")
        self.setGeometry(100, 100, 1000, 600)
        # Layout
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout()
        main_widget.setLayout(layout)
        # Canvas
        self.canvas = SortingCanvas()
        layout.addWidget(self.canvas)
        # Stats Labels
        self.stats_label = QLabel("Operationen: 0")
        self.time_label = QLabel("Laufzeit: 0.000s")
        layout.addWidget(self.stats_label)
        layout.addWidget(self.time_label)
        # Timer und Generator
        self.timer = QTimer()
        self.timer.timeout.connect(self.animation_step)
        self.sorting_generator = None
        self.sorter = None
        self.start_time = None
        self.end_time = None
        # Starte Animation automatisch
        if algorithm == 'Bubble Sort':
            self.start_bubble_sort()
        elif algorithm == 'Insertion Sort':
            self.start_insertion_sort()
        elif algorithm == 'Selection Sort':
            self.start_selection_sort()
        elif algorithm == 'Quick Sort':
            self.start_quick_sort()
        elif algorithm == 'Merge Sort':
            self.start_merge_sort()
        elif algorithm == 'Bucket Sort':
            self.start_bucket_sort()
        elif algorithm == 'Binary Tree Sort':
            self.start_binary_tree_sort()
        elif algorithm == 'Slow Sort':
            self.start_slow_sort()  
        elif algorithm == 'Bogo Sort':
            self.start_bogo_sort()
        # Weitere Algorithmen können hier hinzugefügt werden

    def start_bubble_sort(self):
        self.sorter = Bubblesort(self.canvas.array, self.canvas)
        self.sorting_generator = self.sorter.bubble_sort_generator()
        self.stats_label.setText("Operationen: 0")
        self.start_time = time.time()
        self.timer.start(10)
    def start_insertion_sort(self):
        self.sorter = InsertionSort(self.canvas.array, self.canvas)
        self.sorting_generator = self.sorter.insertion_sort_generator()
        self.stats_label.setText("Operationen: 0")
        self.start_time = time.time()
        self.timer.start(10)
    def start_selection_sort(self):
        self.sorter = SelectionSort(self.canvas.array, self.canvas)
        self.sorting_generator = self.sorter.selection_sort_generator()
        self.stats_label.setText("Operationen: 0")
        self.start_time = time.time()
        self.timer.start(10)
    def start_quick_sort(self):
        self.sorter = QuickSort(self.canvas.array, self.canvas)
        self.sorting_generator = self.sorter.quick_sort_generator()
        self.stats_label.setText("Operationen: 0")
        self.start_time = time.time()
        self.timer.start(10)
    def start_merge_sort(self):
        self.sorter = mergeSort(self.canvas.array, self.canvas)
        self.sorting_generator = self.sorter.merge_sort_generator()
        self.stats_label.setText("Operationen: 0")
        self.start_time = time.time()
        self.timer.start(10)
    def start_bucket_sort(self):
        self.sorter = BucketSort(self.canvas.array, self.canvas)
        self.sorting_generator = self.sorter.bucket_sort_generator()
        self.stats_label.setText("Operationen: 0")
        self.start_time = time.time()
        self.timer.start(10)
    def start_binary_tree_sort(self):
        self.sorter = Binary_Tree_Sort(self.canvas.array, self.canvas)
        self.sorting_generator = self.sorter.tree_sort_generator()
        self.stats_label.setText("Operationen: 0")
        self.start_time = time.time()
        self.timer.start(10)
    def start_slow_sort(self):
        self.sorter = SlowrSort(self.canvas.array, self.canvas)
        self.sorting_generator = self.sorter.slow_sort_generator(0, len(self.canvas.array) - 1)
        self.stats_label.setText("Operationen: 0")
        self.start_time = time.time()
        self.timer.start(10)
    def start_bogo_sort(self):
        self.sorter = bogosort(self.canvas.array, self.canvas)
        self.sorting_generator = self.sorter.bogosort_generator()
        self.stats_label.setText("Operationen: 0")
        self.start_time = time.time()
        self.timer.start(1)
    
    def animation_step(self):
        if self.sorting_generator is None:
            return
        try:
            next(self.sorting_generator)
            self.canvas.update()  # Canvas neu zeichnen
            # Update Stats
            if self.sorter is not None:
                stats_text = f"Operationen: {self.sorter.operations}"
                # Nearly hit Counter für BogoSort anzeigen
                if hasattr(self.sorter, 'nearly_hits'):
                    stats_text += f"\nNearly hits: {self.sorter.nearly_hits}"
                self.stats_label.setText(stats_text)
                if self.start_time:
                    elapsed = time.time() - self.start_time
                    self.time_label.setText(f"Laufzeit: {elapsed:.3f}s")
        except StopIteration:
            self.timer.stop()
            # Alles grün färben wenn fertig
            self.canvas.color_array = ['green'] * len(self.canvas.array)
            self.canvas.update()
            # Endzeit und finale Stats
            if self.start_time:
                self.end_time = time.time()
                elapsed = self.end_time - self.start_time
                self.time_label.setText(f"Laufzeit: {elapsed:.3f}s")
            if self.sorter is not None:
                self.stats_label.setText(f"Operationen: {self.sorter.operations}")

# Auswahl-Menü (Hauptfenster)
class AlgorithmSelector(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sorting Algorithm Selector")
        self.setGeometry(100, 100, 400, 300)
        
        # Haupt-Widget und Layout
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout()
        main_widget.setLayout(layout)
        
        # Titel
        title = QLabel("Wähle einen Sortieralgorithmus:")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 18px; font-weight: bold; margin: 20px;")
        layout.addWidget(title)
        
        # Buttons für Algorithmen
        algorithms = ['Bubble Sort', 'Selection Sort', 'Insertion Sort', 'Quick Sort', 'Merge Sort', 'Bucket Sort', 'Binary Tree Sort', 'Slow Sort', 'Bogo Sort']
        
        for algo in algorithms:
            btn = QPushButton(algo)
            btn.setMinimumHeight(40)
            btn.setStyleSheet("font-size: 14px;")
            btn.clicked.connect(lambda checked, a=algo: self.select_algorithm(a))
            layout.addWidget(btn)
        
        layout.addStretch()
        
        # Referenz zum Visualisierungs-Fenster
        self.visualizer_window = None
    
    def select_algorithm(self, algorithm):
        # Neues Fenster öffnen
        self.visualizer_window = SortingVisualizer(algorithm)
        self.visualizer_window.show()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = AlgorithmSelector()
    window.show()
    sys.exit(app.exec_())
