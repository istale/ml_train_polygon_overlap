import pickle
import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle
import numpy as np

class DatasetVisualizer:
    def __init__(self, dataset_file="train_data.pkl"):
        self.dataset_file = dataset_file
        self.dataset = []
        self.current_index = 0
        
        # Load the dataset
        self.load_dataset()
        
        # Create GUI
        self.create_gui()
        
    def load_dataset(self):
        """Load the dataset from pickle file"""
        try:
            with open(self.dataset_file, 'rb') as f:
                self.dataset = pickle.load(f)
            print(f"Loaded {len(self.dataset)} samples from {self.dataset_file}")
        except FileNotFoundError:
            print(f"Dataset file {self.dataset_file} not found.")
            self.dataset = []
        except Exception as e:
            print(f"Error loading dataset: {e}")
            self.dataset = []
    
    def create_gui(self):
        """Create the GUI for visualizing dataset samples"""
        self.root = tk.Tk()
        self.root.title("Rectangle Overlap Dataset Visualizer")
        self.root.geometry("800x600")
        
        # Create main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # Info label
        self.info_label = ttk.Label(main_frame, text="Dataset Visualizer")
        self.info_label.grid(row=0, column=0, columnspan=3, pady=(0, 10))
        
        # Navigation buttons
        self.prev_button = ttk.Button(main_frame, text="Previous", command=self.previous_sample)
        self.prev_button.grid(row=1, column=0, padx=(0, 5))
        
        self.index_label = ttk.Label(main_frame, text="0/0")
        self.index_label.grid(row=1, column=1, padx=5)
        
        self.next_button = ttk.Button(main_frame, text="Next", command=self.next_sample)
        self.next_button.grid(row=1, column=2, padx=(5, 0))
        
        # Matplotlib figure
        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, main_frame)
        self.canvas.get_tk_widget().grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        
        # Status bar
        self.status_label = ttk.Label(main_frame, text="Ready", relief=tk.SUNKEN, anchor=tk.W)
        self.status_label.grid(row=3, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # Bind keyboard events
        self.root.bind('<Left>', lambda e: self.previous_sample())
        self.root.bind('<Right>', lambda e: self.next_sample())
        
        # Display first sample if available
        if self.dataset:
            self.display_sample()
        else:
            self.status_label.config(text="No data to display")
    
    def display_sample(self):
        """Display the current sample"""
        if not self.dataset:
            return
            
        rectangles, overlap_idx = self.dataset[self.current_index]
        
        # Clear the plot
        self.ax.clear()
        
        # Plot rectangles
        colors = ['red', 'blue', 'green', 'orange', 'purple']  # For candidates
        
        # Plot anchor rectangle (first one) in blue
        anchor = rectangles[0]
        anchor_rect = Rectangle((anchor[0], anchor[1]), 
                               anchor[2] - anchor[0], 
                               anchor[3] - anchor[1],
                               linewidth=2, edgecolor='blue', facecolor='lightblue', alpha=0.5)
        self.ax.add_patch(anchor_rect)
        
        # Plot candidate rectangles
        for i, rect in enumerate(rectangles[1:], 1):
            color = colors[(i-1) % len(colors)]
            candidate_rect = Rectangle((rect[0], rect[1]), 
                                     rect[2] - rect[0], 
                                     rect[3] - rect[1],
                                     linewidth=2, edgecolor=color, facecolor='lightgray', alpha=0.5)
            self.ax.add_patch(candidate_rect)
            
            # Highlight the overlapping candidate
            if i == overlap_idx:
                candidate_rect.set_facecolor('yellow')
                candidate_rect.set_alpha(0.7)
        
        # Set plot properties
        self.ax.set_xlim(0, 100)
        self.ax.set_ylim(0, 100)
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_xlabel("X Coordinate")
        self.ax.set_ylabel("Y Coordinate")
        
        # Add title with sample info
        title_text = f"Sample {self.current_index + 1}/{len(self.dataset)}"
        if overlap_idx > 0:
            title_text += f" - Overlapping Candidate: {overlap_idx}"
        else:
            title_text += " - No Overlap"
        self.ax.set_title(title_text)
        
        # Update canvas
        self.canvas.draw()
        
        # Update index label
        self.index_label.config(text=f"{self.current_index + 1}/{len(self.dataset)}")
        
        # Update status
        self.status_label.config(text=f"Showing sample {self.current_index + 1}")
    
    def next_sample(self):
        """Show the next sample"""
        if not self.dataset:
            return
            
        self.current_index = (self.current_index + 1) % len(self.dataset)
        self.display_sample()
    
    def previous_sample(self):
        """Show the previous sample"""
        if not self.dataset:
            return
            
        self.current_index = (self.current_index - 1) % len(self.dataset)
        self.display_sample()
    
    def run(self):
        """Run the GUI"""
        self.root.mainloop()

if __name__ == "__main__":
    # Create and run the visualizer
    visualizer = DatasetVisualizer()
    visualizer.run()
