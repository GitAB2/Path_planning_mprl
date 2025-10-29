import argparse
import yaml
from reportlab.pdfgen import canvas

def create_grid_map(filename, obstacles, path=None, rows=10, cols=10, cell_size=20, margin=20):
    """
    Create a grid map PDF file with path drawing
    """
    path = path or []
    
    page_width = cols * cell_size + 2 * margin
    page_height = rows * cell_size + 2 * margin
    filename = "map/"+filename
    c = canvas.Canvas(filename, pagesize=(page_width, page_height))
    
    # Draw grid lines
    for i in range(rows + 1):
        y = margin + i * cell_size
        c.line(margin, y, page_width - margin, y)
        
    for j in range(cols + 1):
        x = margin + j * cell_size
        c.line(x, margin, x, page_height - margin)
    
    # Draw obstacles
    for (x, y) in obstacles:
        pdf_y = rows - y - 1
        c.rect(
            margin + x * cell_size,
            margin + pdf_y * cell_size,
            cell_size, cell_size,
            fill=1,
            stroke=0
        )

    # Draw path
    if len(path) >= 2:
        c.setStrokeColorRGB(0, 0, 1)
        c.setLineWidth(3)
        
        for i in range(len(path)-1):
            x1, y1 = path[i]
            x2, y2 = path[i+1]
            
            pdf_y1 = rows - y1 - 1
            pdf_y2 = rows - y2 - 1
            
            start_x = margin + x1 * cell_size + cell_size/2
            start_y = margin + pdf_y1 * cell_size + cell_size/2
            end_x = margin + x2 * cell_size + cell_size/2
            end_y = margin + pdf_y2 * cell_size + cell_size/2
            
            c.line(start_x, start_y, end_x, end_y)
    c.save()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create grid map with path")
    parser.add_argument("--param",type=str,default="yaml/10x10.yaml", help="Input file containing map and obstacles")
    parser.add_argument("--output",type=str,default="10_map.pdf", help='output file with the schedule')
    args = parser.parse_args()

    # Read from input file
    try:
        with open(args.param, 'r') as param_file:
            param = yaml.load(param_file, Loader=yaml.FullLoader)
    except yaml.YAMLError as exc:
        print(f"Error loading YAML file: {exc}")
        exit(1)
    except FileNotFoundError:
        print(f"YAML file not found: {args.param}")
        exit(1)

    dimension = param["map"]["dimensions"]
    obstacles = param["map"]["obstacles"]
    create_grid_map(args.output, obstacles, rows=dimension[0], cols=dimension[1])
    
