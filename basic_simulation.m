% Fluid simulation by using Finite Difference & Runge-Kutta method for
% particle advection.

% A finite difference is a mathematical expression of the form 
% f(x + b) - f(x + a) used to approximate derivatives, analyze sequences,
% and solve differential equations numerically.

% Particle advection is the process of moving particles along a flow 
% field—such as fluid, wind, smoke, or a vector field—over time.

% A differential equation is a mathematical equation that relates one or 
% more unknown functions and their derivatives

% A derivative is the change of output to the change of input over the time
% of a function.

% Simulation parameters
grid_size       = 200;
aspect_ratio    = 2;
% 3 x 3 matrix where everything is divided by 4, so 0.25 instead of 1
jacobi_stencil   = [0 1 0; 1 0 1; 0 1 0] / 4; % Stencil for Jacobi method

grid_mid_y = round(grid_size / 2);
% Distance to center, so 100 = round(2.5) = 3, so grid_mid_y:3;
distance_to_center = max(1, round(grid_size * 0.025));

% start:stop value so 1:grid_size means start from one and count up until
% you get to grid_size; So below is a live counter of the grid
[X, Y] = meshgrid(1:grid_size * aspect_ratio, 1:grid_size);

% Fill the variables with grids of zeroes
[pressure, velocity, velocity_fields] = deal(zeros( ...
    grid_size, ...
    grid_size * aspect_ratio ...
));

% Initial position of particles
% grid_mid_y - distance_to_center = 47 : 53 so a total of 7 rows high;
% Why 7? 47, 48, 49, 50, 51, 52, 53;
[px, py] = meshgrid(5:8, grid_mid_y - distance_to_center : grid_mid_y + distance_to_center); 
% Numel counts the total number of elements in the 2D grid 
% Reshape then forms our total elements into a [elements]x1 column vector instead.
px = reshape(px, numel(px), 1);
py = reshape(py, numel(py), 1);

% Save for the initial inflow
px_inflow = px;
py_inflow = py;

% Just figure creates a new window, so we use a specific idx
window = figure(1); % Always use idx 1 for our window

h_plot = plot(px, py, '.', 'MarkerSize', 1);
axis equal;
axis([0 grid_size * aspect_ratio 0 grid_size]);

% MAIN
% Simulation loop (stops when window closes)
while ishandle(window)
    % Set initial velocity in a specific region
    velocity( ...
        grid_mid_y - distance_to_center : grid_mid_y + distance_to_center, ...
        5:8 ...
    ) = 0.5; % Speed of simulation

    % Compute right-hand side for pressure equation
    pressure_rh = -divergence(velocity, velocity_fields);

    % Jacobi iteration to solve for pressure, lower the iteration the
    % faster the simulation
    for i = 1:40
        pressure = conv2(pressure, jacobi_stencil, 'same') + pressure_rh / 2;
    end

    % Compute velocity gradient and update velocities for non-boundary pixels
    [dx, dy] = gradient(pressure);
    velocity(2:end-1, 2:end-1) = velocity(2:end-1, 2:end-1) - dx(2:end-1, 2:end-1);
    velocity_fields(2:end-1, 2:end-1) = velocity_fields(2:end-1, 2:end-1) - dy(2:end-1, 2:end-1);

    % Advect velocity field using Runge-Kutta 4th order method (-1 = backward)
    [pressure_velocity, pressure_velocity_fields] = RK4(X, Y, velocity, velocity_fields, -1);

    % Clamp coordinates inside the grid so velocity never gets NaNs at the borders
    pressure_velocity = min(max(pressure_velocity, 1), grid_size * aspect_ratio);
    pressure_velocity_fields = min(max(pressure_velocity_fields, 1), grid_size);

    velocity = interp2(velocity, pressure_velocity, pressure_velocity_fields);
    velocity_fields = interp2(velocity_fields, pressure_velocity, pressure_velocity_fields);

    % Advect particles using Runge-Kutta 4th order method (1 = forward)
    [px, py] = RK4(px, py, velocity, velocity_fields, 1);

    % Remove particles that left the grid (became NaN)
    valid = ~isnan(px) & ~isnan(py);
    px = px(valid);
    py = py(valid);

    % Add new inflow particles every frame to form a continuous stream
    px = [px; px_inflow];
    py = [py; py_inflow];

    % Visualization of particle positions
    set(h_plot, 'XData', px, 'YData', py);
    drawnow limitrate;
end

% Runge–Kutta methods are a family of iterative numerical techniques used
% to approximate solutions to ordinary differential equations (ODEs).
% k_1 = f(t_n,y_n) # Slope at the start
% k_2 = f(t_n + \frac{h}{2},y_n + \frac{h}{2} * k_1) # First midpoint slope
% k_3 = f(t_n + \frac{h}{2}, y_n + \frac{h}{2} * k_2) # Second midpoint
% slope
% k_4 = f(t_n + h, y_n + h * k_3) # Slope at the end

% (vx, vy) = (t_n + \frac{h}{2})!
% y_n = (px, py)
% y_n + \frac{h}{2} * k_2 = (px + h/2 * k2x, py + h/2 * k2y)

% interp2 (3 arguments) so Vq = interp(V, Xq, Yq);
% V = known values at (x, y);
% Xq and Yq = The query coordinates where you want to estimate values 
% (like your (px, py) points).
% Interpolation is a way of estimating an unknown value that 
% lies between known data points.
% Vq = The estimated interpolated values at (Xq, Yq).

% Function for Runge-Kutta 4th order method for advection
% pressure_x, pressure_y, velocity, velocity_field
function [return_x, return_y] = RK4(px, py, vx, vy, h)
    Fx = griddedInterpolant(vx, 'linear', 'none');
    Fy = griddedInterpolant(vy, 'linear', 'none');
    
    k1x = Fx(py, px);
    k1y = Fy(py, px);
    k2x = Fx(py + h/2 * k1y, px + h/2 * k1x);
    k2y = Fy(py + h/2 * k1y, px + h/2 * k1x);
    k3x = Fx(py + h/2 * k2y, px + h/2 * k2x);
    k3y = Fy(py + h/2 * k2y, px + h/2 * k2x);
    k4x = Fx(py + h * k3y,   px + h * k3x);
    k4y = Fy(py + h * k3y,   px + h * k3x);
    
    return_x = px + h/6 * (k1x + 2*k2x + 2*k3x + k4x);
    return_y = py + h/6 * (k1y + 2*k2y + 2*k3y + k4y);
end
