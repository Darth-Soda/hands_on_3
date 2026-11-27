function P = circle_traj(center, radius, normal, n)
% n points on a circle of given radius, centre and plane normal (all in mm).
nrm = normal(:)'/norm(normal); a = cross(nrm,[1 0 0]);
if norm(a) < 1e-6, a = cross(nrm,[0 1 0]); end
a = a/norm(a); b = cross(nrm,a); s = linspace(0,2*pi,n)';
P = center(:)' + radius*(cos(s)*a + sin(s)*b);
end
